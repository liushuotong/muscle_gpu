#include <cmath>
#include <cstring>
#include "gpu/consistency.h"
#include "gpu/exact_posterior.h"
#include "avxpair.h"
#include "gpu/dispatch.h"
#include "gpu/backend_registry.h"
// Modified 2026-10-08: MUSCLE GPU backend integration; see ../../NOTICE.md (GPLv3).
#include "muscle.h"
#include "mpcflat.h"
#include "tree.h"
#include "locallock.h"
#include "gpu/dispatch.h"
#include "gpu/stage_trace.h"

void MPCFlat::Clear()
	{
	m_MyInputSeqs = 0;
	m_UniqueSeqs.Clear();
	if (m_MSA != 0)
		delete m_MSA;
	m_MSA = 0;
	m_Labels.clear();
	m_LabelToIndex.clear();
	m_Upgma5.Clear();
	m_GuideTree.Clear();
	m_DistMx.clear();
	m_Pairs.clear();
	m_JoinIndexes1.clear();
	m_JoinIndexes2.clear();
	m_Weights.clear();
	FreeSparsePosts();
	FreeProgMSAs();
	}

uint MPCFlat::GetMyInputSeqIndex(const string &Label) const
	{
	unordered_map<string, uint>::const_iterator iter =
	  m_LabelToIndex.find(Label);
	asserta(iter != m_LabelToIndex.end());
	uint Index = iter->second;
	return Index;
	}

const char *MPCFlat::GetLabel(uint SeqIndex) const
	{
	const char *Label = m_MyInputSeqs->GetLabel(SeqIndex);
	return Label;
	}

uint MPCFlat::GetSeqLength(uint SeqIndex) const
	{
	uint L = m_MyInputSeqs->GetSeqLength(SeqIndex);
	return L;
	}

const Sequence *MPCFlat::GetSequence(uint SeqIndex) const
	{
	const Sequence *s = m_MyInputSeqs->GetSequence(SeqIndex);
	return s;
	}

const byte *MPCFlat::GetBytePtr(uint SeqIndex) const
	{
	const byte *Ptr = m_MyInputSeqs->GetBytePtr(SeqIndex);
	return Ptr;
	}

uint MPCFlat::GetPairIndex(uint SMI1, uint SMI2) const
	{
	const uint n = GetSeqCount();
	asserta(SMI1 < SMI2 && SMI2 < n);
	const uint64 index = uint64(SMI1)*(2ull*n-SMI1-1)/2 + SMI2-SMI1-1;
	asserta(index < m_Pairs.size());
	return uint(index);
	}

const pair<uint, uint> &MPCFlat::GetPair(uint PairIndex) const
	{
	assert(PairIndex < SIZE(m_Pairs));
	return m_Pairs[PairIndex];
	}

void MPCFlat::AllocPairCount(uint PairCount)
	{
	asserta(PairCount > 0);

	if (PairCount < SIZE(*m_ptrSparsePosts))
		return;

	m_SparsePosts1.resize(PairCount);
	m_SparsePosts2.resize(PairCount);
	}

MySparseMx &MPCFlat::GetSparsePost(uint PairIndex)
	{
	asserta(PairIndex < SIZE(*m_ptrSparsePosts));
	MySparseMx *Mx = (*m_ptrSparsePosts)[PairIndex];
	if (Mx == 0)
		{
		Mx = new MySparseMx;
		(*m_ptrSparsePosts)[PairIndex] = Mx;
		}
	return *Mx;
	}

MySparseMx &MPCFlat::GetUpdatedSparsePost(uint PairIndex)
	{
	asserta(PairIndex < SIZE(*m_ptrUpdatedSparsePosts));
	MySparseMx *Mx = (*m_ptrUpdatedSparsePosts)[PairIndex];
	if (Mx == 0)
		{
		Mx = new MySparseMx;
		(*m_ptrUpdatedSparsePosts)[PairIndex] = Mx;
		}
	return *Mx;
	}

uint MPCFlat::GetSeqCount() const
	{
	asserta(m_MyInputSeqs != 0);
	uint SeqCount = m_MyInputSeqs->GetSeqCount();
	return SeqCount;
	}

void MPCFlat::InitSeqs(MultiSequence *InputSeqs)
	{
	m_MyInputSeqs = InputSeqs;
	const uint SeqCount = GetSeqCount();

	m_Labels.clear();
	m_LabelToIndex.clear();
	for (uint i = 0; i < SeqCount; ++i)
		{
		const Sequence *Seq = InputSeqs->GetSequence(i);

		const string &Label = Seq->GetLabel();
		m_Labels.push_back(Label);

		if (m_LabelToIndex.find(Label) != m_LabelToIndex.end())
			Die("Duplicate label >%s", Label.c_str());
		m_LabelToIndex[Label] = i;
		}
	}

void MPCFlat::InitPairs()
	{
	const uint SeqCount = GetSeqCount();
	m_Pairs.clear();
	const uint64 pairs = uint64(SeqCount)*(SeqCount-1)/2;
	if (pairs > INT_MAX)
		Die("Too many pairs for the alignment backend");
	m_Pairs.reserve(size_t(pairs));
	for (uint x = 0; x < SeqCount; ++x)
		for (uint y = x+1; y < SeqCount; ++y)
			m_Pairs.emplace_back(x, y);
	}

void MPCFlat::InitDistMx()
	{
	const uint SeqCount = GetSeqCount();
	m_DistMx.clear();
	m_DistMx.resize(SeqCount);
	for (uint i = 0; i < SeqCount; ++i)
		{
		m_DistMx[i].resize(SeqCount, FLT_MAX);
		m_DistMx[i][i] = 0;
		}
	}

void MPCFlat::Consistency()
	{
	const uint SeqCount = GetSeqCount();
	if (SeqCount < 3)
		return;

#ifdef MUSCLE_CUDA_ENABLED
	if (optset_align && !optset_super5 && !optset_super4 && optset_backend &&
	  opt_backend == "gpu" && g_Alpha == ALPHA_Amino && !Mega::m_Loaded &&
	  m_ConsistencyIterCount > 0)
		{
		muscle_gpu::BackendOptions opts;
		string reason;
		if (!muscle_gpu::ResolveBackendOptions(opts, reason))
			Die("%s", reason.c_str());
		muscle_gpu::BackendConfig config;
		config.device = opts.device;
		config.device_budget_bytes = opts.device_budget_bytes;
		const uint64_t budget = muscle_gpu::ResolveDeviceBudget(config, reason);
		vector<muscle_gpu::SparsePairView> views;
		views.reserve(m_Pairs.size());
		for (uint k = 0; k < m_Pairs.size(); ++k)
			{
			auto &mx = GetSparsePost(k);
			const auto &pr = m_Pairs[k];
			views.push_back({pr.first, pr.second, mx.m_LX, mx.m_LY, mx.m_Offsets, mx.m_ValueVec});
			}
		vector<float> scores;
		muscle_gpu::StageTrace::Scope trace("consistency.sparse", "cuda");
		const auto status = muscle_gpu::DeviceConsistency(views, SeqCount,
		  m_ConsistencyIterCount, opts.device, budget, scores, reason);
		if (status == muscle_gpu::ConsistencyResult::Failed)
			Die("CUDA consistency failed: %s", reason.c_str());
		if (status == muscle_gpu::ConsistencyResult::Completed)
			{
			trace.SetNnz(scores.size());
			ProgressLog("CUDA consistency: %u iterations, %llu entries\n", m_ConsistencyIterCount,
			  (unsigned long long) scores.size());
			if (opts.verify)
				for (uint iter = 0; iter < m_ConsistencyIterCount; ++iter)
					ConsIter(iter);
			size_t i = 0;
			for (uint k = 0; k < m_Pairs.size(); ++k)
				{
				auto &mx = GetSparsePost(k);
				for (uint p = 0; p < mx.m_Offsets[mx.m_LX]; ++p, ++i)
					{
					if (i >= scores.size() || !(scores[i] >= 0.0f) || !std::isfinite(scores[i]))
						Die("invalid CUDA consistency score at pair %u, offset %u", k, p);
					const float ref = mx.GetProb_Offset(p);
					if (opts.verify && memcmp(&scores[i], &ref, sizeof(float)))
						Die("consistency differs at pair %u, offset %u", k, p);
					mx.SetProb_Offset(p, scores[i]);
					}
				}
			asserta(i == scores.size());
			return;
			}
		trace.SetFallbackReason(reason);
		ProgressLog("CPU consistency: %s\n", reason.c_str());
		}
#endif

	for (uint Iter = 0; Iter < m_ConsistencyIterCount; ++Iter)
		ConsIter(Iter);
	}

void MPCFlat::CalcGuideTree()
	{
	if (opt(randomchaintree))
		{
		CalcGuideTree_RandomChain();
		return;
		}

	m_Upgma5.Init(m_Labels, m_DistMx);
	m_Upgma5.FixEADistMx();

	m_Upgma5.Run(LINKAGE_Biased, m_GuideTree);
	PermTree(m_GuideTree, m_TreePerm);
	if (optset_guidetreeout)
		{
		const string &FN = opt(guidetreeout);
		Progress("Saving guide tree [%s] to %s\n",
		  TREEPERMToStr(m_TreePerm), FN.c_str());
		m_GuideTree.ToFile(FN);
		Progress("Quitting.\n");
		exit(0);
		}
	}

void MPCFlat::CalcJoinOrder()
	{
	GetGuideTreeJoinOrder(m_GuideTree, m_LabelToIndex,
	  m_JoinIndexes1, m_JoinIndexes2);
	ValidateJoinOrder(m_JoinIndexes1, m_JoinIndexes2);
	}

bool MPCFlat::UseExactProteinPath() const
	{
	return optset_align && !optset_super5 && !optset_super4 &&
	  g_Alpha == ALPHA_Amino && !Mega::m_Loaded;
	}

void MPCFlat::CalcPosteriors()
	{
#if 0//TRACE
	{
	Log("MPCFlat::CalcPosteriors SIZE(m_SparsePosts1)=%u SIZE(m_SparsePosts2)=%u\n",
	  SIZE(m_SparsePosts1), SIZE(m_SparsePosts2));
	for (uint i = 0; i < SIZE(m_SparsePosts1); ++i)
		{
		const MySparseMx *M = m_SparsePosts1[i];
		Log("m_SparsePosts1[%u]=[%p]", i, M);
		if (M != 0)
			Log(" maxlx %u\n", M->m_MaxLX);
		Log("\n");
		}
	for (uint i = 0; i < SIZE(m_SparsePosts2); ++i)
		{
		const MySparseMx *M = m_SparsePosts2[i];
		Log("m_SparsePosts2[%u]=[%p]", i, M);
		if (M != 0)
			Log(" maxlx %u\n", M->m_MaxLX);
		Log("\n");
		}
	}
#endif

	uint PairCount = SIZE(m_Pairs);
	asserta(PairCount > 0);

	// T03/T06: an explicitly requested backend (or the -cpu_batch regression
	// switch) computes all pairs through the batch interface and commits them
	// here, in original pair order. Native CPU dispatch continues below.
	{
	std::string BackendReason;
	if (muscle_gpu::RunPairBackendPosteriors(*this, BackendReason))
		return;
	}

	// One wall-clock record for the CPU loop.  The scope is a no-op when
	// -stage_trace was not given, and it never adds per-cell instrumentation.
	muscle_gpu::StageTrace::Scope CpuLoopScope("calc_posteriors.cpu_loop", "cpu");
	{
	uint64_t TotalCells = 0;
	for (uint k = 0; k < PairCount; ++k)
		{
		const pair<uint, uint> &Pr = m_Pairs[k];
		TotalCells += uint64_t(GetSeqLength(Pr.first))*uint64_t(GetSeqLength(Pr.second));
		}
	CpuLoopScope.SetCells(TotalCells);
	}

	unsigned ThreadCount = GetRequestedThreadCount();
	uint PairCounter = 0;
	if (UseExactProteinPath())
		{
		// Keep the original five-state recurrences. Only the workspaces
		// and the score/CSR consumer change. No shared allocator in DP.
#pragma omp parallel num_threads(ThreadCount)
			{
			vector<float> fwd, bwd;
#ifdef MUSCLE_AVX2_PAIRS
			DiagonalPair dp;
			const bool avx = __builtin_cpu_supports("avx2");
#endif
			muscle_gpu::PosteriorWorkspace scratch;
			muscle_gpu::SparsePosterior sparse;
#pragma omp for schedule(dynamic, 4)
			for (int k = 0; k < int(PairCount); ++k)
				{
				const auto &pr = m_Pairs[k];
				const uint x = pr.first, y = pr.second;
				const uint lx = GetSeqLength(x), ly = GetSeqLength(y);
				if (!lx || !ly || double(lx)*ly*5 + 100 > double(INT_MAX))
					Die("Invalid HMM dimensions %u, %u", lx, ly);
				const byte *sx = GetBytePtr(x), *sy = GetBytePtr(y);
				float ea;
#ifdef MUSCLE_AVX2_PAIRS
				if (avx && lx >= 8 && ly >= 8)
					{
					dp.Compute(sx, lx, sy, ly);
					ea = scratch.FromDiagonals(dp.match.data(), dp.base.data(), lx, ly, sparse);
					}
				else
#endif
					{
					const size_t count = size_t(HMMSTATE_COUNT)*(lx+1)*(ly+1);
					if (fwd.size() < count)
						{
						fwd.resize(count);
						bwd.resize(count);
						}
					CalcFwdFlat(sx, lx, sy, ly, fwd.data());
					CalcBwdFlat(sx, lx, sy, ly, bwd.data());
					const float z = CalcTotalProbFlat(fwd.data(), bwd.data(), lx, ly);
					ea = scratch.FromPlanes(fwd.data(), bwd.data(), z, lx, ly, sparse);
					}
				auto &mx = GetSparsePost(k);
				sparse.Store(mx, lx, ly);
				mx.m_X = sx;
				mx.m_Y = sy;
				m_DistMx[x][y] = m_DistMx[y][x] = ea;
				Lock();
				ProgressStep(PairCounter++, PairCount, "Calc posteriors");
				Unlock();
				}
			}
		return;
		}
#pragma omp parallel for num_threads(ThreadCount)
	for (int PairIndex = 0; PairIndex < (int) PairCount; ++PairIndex)
		{
		Lock();
		ProgressStep(PairCounter++, PairCount, "Calc posteriors");
		Unlock();

		CalcPosterior(PairIndex);
		}
	}

void MPCFlat::Refine()
	{
	const uint SeqCount = GetSeqCount();
	if (SeqCount < 3)
		return;
	for (uint Iter = 0; Iter < m_RefineIterCount; ++Iter)
		{
		ProgressStep(Iter, m_RefineIterCount, "Refining");
		RefineIter();
		}
	}

void MPCFlat::Run_Super4(MultiSequence *ConsensusSeqs)
	{
	assert(ConsensusSeqs != 0);
	Clear();

	const uint SeqCount = ConsensusSeqs->GetSeqCount();
	asserta(SeqCount > 1);

	uint PairCount = (SeqCount*(SeqCount-1))/2;
	AllocPairCount(PairCount);

	InitSeqs(ConsensusSeqs);
	InitPairs();
	InitDistMx();
	CalcPosteriors();
	Consistency();
	CalcGuideTree();
	}

// The second consistency buffer is unused after the final iteration.
// During progressive merges either sequence can occur on the left. Store
// the reverse CSR once so a worker can own a disjoint range of columns.
static void PrepareReverseRows(MPCFlat &msa)
	{
	for (uint i = 0; i < msa.m_Pairs.size(); ++i)
		{
		const auto &m = msa.GetSparsePost(i);
		auto &r = msa.GetUpdatedSparsePost(i);
		r.m_LX = m.m_LY;
		r.m_LY = m.m_LX;
		r.m_X = m.m_Y;
		r.m_Y = m.m_X;
		r.m_VecSize = m.m_Offsets[m.m_LX];
		r.AllocLX(r.m_LX);
		r.AllocVec(r.m_VecSize);
		}
	const int count = int(msa.m_Pairs.size());
	const unsigned threads = GetRequestedThreadCount();
#pragma omp parallel num_threads(threads)
		{
		vector<uint> cursor;
#pragma omp for schedule(static)
		for (int i = 0; i < count; ++i)
			{
			const auto &m = msa.GetSparsePost(i);
			auto &r = msa.GetUpdatedSparsePost(i);
			std::fill_n(r.m_Offsets, r.m_LX + 1, 0u);
			for (uint p = 0; p < r.m_VecSize; ++p)
				++r.m_Offsets[m.GetCol_Offset(p) + 1];
			for (uint j = 1; j <= r.m_LX; ++j)
				r.m_Offsets[j] += r.m_Offsets[j-1];
			cursor.assign(r.m_Offsets, r.m_Offsets + r.m_LX);
			for (uint x = 0; x < m.m_LX; ++x)
				for (uint p = m.m_Offsets[x]; p < m.m_Offsets[x+1]; ++p)
					{
					const uint t = cursor[m.GetCol_Offset(p)]++;
					r.SetCol_Offset(t, x);
					r.SetProb_Offset(t, m.GetProb_Offset(p));
					}
			}
		}
	}

void MPCFlat::Run(MultiSequence *OriginalInputSeqs)
	{
	assert(OriginalInputSeqs != 0);
	Clear();

	m_D.Run(*OriginalInputSeqs);
	m_D.Validate();
	
	MultiSequence *UniqueSeqs = &m_UniqueSeqs;
	m_D.GetUniqueSeqs(*UniqueSeqs);

	const uint SeqCount = UniqueSeqs->GetSeqCount();
	if (SeqCount == 1)
		{
		m_MSA = new MultiSequence;
		m_MSA->Copy(*OriginalInputSeqs);
		return;
		}
	unordered_map<string, vector<string> > RepSeqLabelToDupeLabels;
	m_D.GetRepLabelToDupeLabels(RepSeqLabelToDupeLabels);
	const uint DupeCount = SIZE(RepSeqLabelToDupeLabels);

	const uint64 pairCount64 = uint64(SeqCount)*(SeqCount-1)/2;
	if (pairCount64 > INT_MAX)
		Die("Too many pairs for the alignment backend");
	const uint PairCount = uint(pairCount64);
	AllocPairCount(PairCount);

	InitSeqs(UniqueSeqs);
	InitPairs();
	InitDistMx();
	CalcPosteriors();
	CalcGuideTree();

	// The previous implementation discarded all tree weights after
	// checking their sum. Retain the diagnostic in debug builds.
#ifndef NDEBUG
	m_CW.Run(*m_MyInputSeqs, m_GuideTree, m_Weights);
	asserta(SIZE(m_Weights) == SeqCount);
	double Sum = 0;
	for (float w : m_Weights) Sum += w*SeqCount;
	asserta(feq(Sum, SeqCount));
#endif
	m_Weights.assign(SeqCount, 1.0f);

	Consistency();
	CalcJoinOrder();
	if (UseExactProteinPath())
		{
		muscle_gpu::StageTrace::Scope trace("profile.reverse_index", "cpu");
		PrepareReverseRows(*this);
		}
	{
	muscle_gpu::StageTrace::Scope trace("profile.progressive", "cpu");
	ProgressiveAlign();
	}
	{
	muscle_gpu::StageTrace::Scope trace("profile.refinement", "cpu");
	Refine();
	}
	m_Profile = ProfileWorkspace{};
	asserta(m_MSA != 0);
	SortMSA();

	if (DupeCount > 0)
		InsertDupes(RepSeqLabelToDupeLabels);
	}

void MPCFlat::SortMSA()
	{
	if (opt(input_order))
		SortMSA_ByInputOrder();
	else
		{
		opt(tree_order);
		SortMSA_ByGuideTree();
		}
	}

void MPCFlat::GetLabelToMSASeqIndex(unordered_map<string, uint> &LabelToMSASeqIndex) const
	{
	LabelToMSASeqIndex.clear();
	const uint SeqCount = GetSeqCount();
	asserta(m_MSA->GetSeqCount() == SeqCount);
	for (uint i = 0; i < SeqCount; ++i)
		{
		const string &Label = m_MSA->GetLabelStr(i);
		if (LabelToMSASeqIndex.find(Label) != LabelToMSASeqIndex.end())
			Die("Duplicate label >%s", Label.c_str());
		LabelToMSASeqIndex[Label] = i;
		}
	}

void MPCFlat::SortMSA_ByGuideTree()
	{
	const uint SeqCount = GetSeqCount();
	unordered_map<string, uint> LabelToMSASeqIndex;
	GetLabelToMSASeqIndex(LabelToMSASeqIndex);

	const uint LeafCount = m_GuideTree.GetLeafCount();
	asserta(LeafCount == SeqCount);
	const Tree &T = m_GuideTree;
	uint Node = T.FirstDepthFirstNode();
	vector<const Sequence *> SortedSeqs;
	for (;;)
		{
		if (T.IsLeaf(Node))
			{
			string Label;
			T.GetLabel(Node, Label);
			unordered_map<string, uint>::const_iterator p =
			  LabelToMSASeqIndex.find(Label);
			if (p == LabelToMSASeqIndex.end())
				Die("MPCFlat::SortMSA_ByGuideTree not found >%s", Label.c_str());
			uint MSASeqIndex = p->second;
			const Sequence *Seq = m_MSA->GetSequence(MSASeqIndex);
			SortedSeqs.push_back(Seq);
			}

		Node = T.NextDepthFirstNode(Node);
		if (Node == NULL_NEIGHBOR)
			break;
		}

	for (uint i = 0; i < SeqCount; ++i)
		m_MSA->m_Seqs[i] = SortedSeqs[i];
	}

void MPCFlat::SortMSA_ByInputOrder()
	{
	const uint SeqCount = GetSeqCount();
	unordered_map<string, uint> LabelToMSASeqIndex;
	GetLabelToMSASeqIndex(LabelToMSASeqIndex);

	vector<const Sequence *> SortedSeqs;
	for (uint i = 0; i < SeqCount; ++i)
		{
		const string &Label = m_MyInputSeqs->GetLabelStr(i);
		unordered_map<string, uint>::const_iterator p =
		  LabelToMSASeqIndex.find(Label);
		if (p == LabelToMSASeqIndex.end())
			Die("MPCFlat::SortMSA_ByInputOrder(), missing >%s", Label.c_str());
		uint MSASeqIndex = p->second;
		const Sequence *Seq = m_MSA->GetSequence(MSASeqIndex);
		SortedSeqs.push_back(Seq);
		}
	for (uint i = 0; i < SeqCount; ++i)
		m_MSA->m_Seqs[i] = SortedSeqs[i];
	}

void MPCFlat::InsertDupes(
  const unordered_map<string, vector<string> > &RepSeqLabelToDupeLabels)
	{
	MultiSequence *UpdatedMSA = new MultiSequence;
	const uint SeqCount = m_MSA->GetSeqCount();
	for (uint SeqIndex = 0; SeqIndex < SeqCount; ++SeqIndex)
		{
		const Sequence *OldSeq = m_MSA->GetSequence(SeqIndex);
		Sequence *NewSeq = Sequence::NewSequence();
		const string &Label = OldSeq->m_Label;
		NewSeq->m_Label = Label;
		NewSeq->m_CharVec = OldSeq->m_CharVec;

		UpdatedMSA->AddSequence(NewSeq, false);
		unordered_map<string, vector<string> >::const_iterator iter =
		  RepSeqLabelToDupeLabels.find(Label);
		if (iter != RepSeqLabelToDupeLabels.end())
			{
			const vector<string> &DupeLabels = iter->second;
			for (uint i = 0; i < SIZE(DupeLabels); ++i)
				{
				Sequence *DupeSeq = Sequence::_NewSequence();
				DupeSeq->m_Label = DupeLabels[i];
				DupeSeq->m_CharVec = OldSeq->m_CharVec;
				UpdatedMSA->AddSequence(DupeSeq, true);
				}
			}
		}
	delete m_MSA;
	m_MSA = UpdatedMSA;
	}
