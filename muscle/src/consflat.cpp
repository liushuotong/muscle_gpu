#include "muscle.h"
#include "mpcflat.h"
#include "avxpair.h"
#include "locallock.h"

namespace {
struct ColumnEntry
	{
	uint y;
	float probability;
	};

// Transpose one Y,Z sparse matrix so Z can be read row-wise. Row order
// within each column is stable. Only the current worker's Y is retained.
struct ColumnIndex
	{
	vector<uint> offsets;
	vector<ColumnEntry> entries;

	void Build(const MySparseMx &yz, vector<uint> &cursor)
		{
		const uint nnz = yz.m_Offsets[yz.m_LX];
		offsets.assign(yz.m_LY + 1, 0);
		entries.resize(nnz);
		for (uint p = 0; p < nnz; ++p)
			++offsets[yz.GetCol_Offset(p) + 1];
		for (uint z = 1; z <= yz.m_LY; ++z)
			offsets[z] += offsets[z - 1];
		cursor = offsets;
		for (uint y = 0; y < yz.m_LX; ++y)
			for (uint p = yz.m_Offsets[y]; p < yz.m_Offsets[y + 1]; ++p)
				{
				const uint z = yz.GetCol_Offset(p);
				entries[cursor[z]++] = {y, yz.GetProb_Offset(p)};
				}
		}
	};

// Same upper-triangle numbering as MPCFlat::InitPairs, using a wide
// intermediate. No tree lookup in the inner loop over all third sequences.
inline uint PairIndex(uint x, uint y, uint n)
	{
	assert(x < y && y < n);
	return uint(uint64(x)*(2ull*n - x - 1)/2 + (y - x - 1));
	}

// Each worker owns all output pairs with the same Y. A (Y,Z) column
// index can then serve every X < Y. For each output cell, visit Z and
// the intermediate residue in the same order as ConsPair. WeightZ is
// always 1 in the reference. Never re-threshold the updated support.
void ConsistencyForY(MPCFlat &msa, uint y)
	{
	const uint n = msa.GetSeqCount();
	const uint ly = msa.GetSeqLength(y);
	vector<ColumnIndex> columns(n - y - 1);
	vector<uint> cursor;
	for (uint z = y + 1; z < n; ++z)
		columns[z - y - 1].Build(msa.GetSparsePost(PairIndex(y, z, n)), cursor);

	vector<float> storage;
	for (uint x = 0; x < y; ++x)
		{
		const uint xy = PairIndex(x, y, n);
		const MySparseMx &old = msa.GetSparsePost(xy);
		const uint lx = msa.GetSeqLength(x);
		storage.assign(size_t(lx)*ly, 0.0f);
		float *post = storage.data();
		for (uint i = 0; i < lx; ++i)
			for (uint p = old.m_Offsets[i]; p < old.m_Offsets[i + 1]; ++p)
				post[size_t(i)*ly + old.GetCol_Offset(p)] = 2*old.GetProb_Offset(p);

		for (uint z = 0; z < x; ++z)
			{
			const MySparseMx &zx = msa.GetSparsePost(PairIndex(z, x, n));
			const MySparseMx &zy = msa.GetSparsePost(PairIndex(z, y, n));
			for (uint k = 0; k < zx.m_LX; ++k)
				for (uint p = zx.m_Offsets[k]; p < zx.m_Offsets[k + 1]; ++p)
					{
					float *row = post + size_t(zx.GetCol_Offset(p))*ly;
					const float px = zx.GetProb_Offset(p);
					for (uint q = zy.m_Offsets[k]; q < zy.m_Offsets[k + 1]; ++q)
						row[zy.GetCol_Offset(q)] += px*zy.GetProb_Offset(q);
					}
			}
		for (uint z = x + 1; z < y; ++z)
			{
			const MySparseMx &xz = msa.GetSparsePost(PairIndex(x, z, n));
			const MySparseMx &zy = msa.GetSparsePost(PairIndex(z, y, n));
			for (uint i = 0; i < lx; ++i)
				for (uint p = xz.m_Offsets[i]; p < xz.m_Offsets[i + 1]; ++p)
					{
					const uint k = xz.GetCol_Offset(p);
					const float px = xz.GetProb_Offset(p);
					float *row = post + size_t(i)*ly;
					for (uint q = zy.m_Offsets[k]; q < zy.m_Offsets[k + 1]; ++q)
						row[zy.GetCol_Offset(q)] += px*zy.GetProb_Offset(q);
					}
			}
		for (uint z = y + 1; z < n; ++z)
			{
			const MySparseMx &xz = msa.GetSparsePost(PairIndex(x, z, n));
			const ColumnIndex &zy = columns[z - y - 1];
			for (uint i = 0; i < lx; ++i)
				for (uint p = xz.m_Offsets[i]; p < xz.m_Offsets[i + 1]; ++p)
					{
					const uint k = xz.GetCol_Offset(p);
					const float px = xz.GetProb_Offset(p);
					float *row = post + size_t(i)*ly;
					for (uint q = zy.offsets[k]; q < zy.offsets[k + 1]; ++q)
						row[zy.entries[q].y] += px*zy.entries[q].probability;
					}
			}
		MySparseMx &out = msa.GetUpdatedSparsePost(xy);
		out.UpdateFromPost(old, post, n);
		out.m_X = old.m_X;
		out.m_Y = old.m_Y;
		out.m_VecSize = old.m_Offsets[lx];
		}
	}
} // namespace

void MPCFlat::ConsIter(uint Iter)
	{
	uint PairCount = SIZE(m_Pairs);
	asserta(PairCount > 0);
	unsigned ThreadCount = GetRequestedThreadCount();
	if (UseExactProteinPath())
		{
		const int n = int(GetSeqCount());
		// Allocate on the coordinator before parallel writes. In particular
		// the legacy allocator's process-wide counters are not atomic.
		for (uint xy = 0; xy < PairCount; ++xy)
			{
			const MySparseMx &src = GetSparsePost(xy);
			MySparseMx &dst = GetUpdatedSparsePost(xy);
			dst.AllocLX(src.m_LX);
			dst.AllocVec(src.m_Offsets[src.m_LX]);
			}
		// ProgressStep initializes its denominator on the zero-th call.
		ProgressStep(0, PairCount, "Consistency (%u/%u)", Iter + 1, m_ConsistencyIterCount);
		uint done = 0;
#ifdef MUSCLE_AVX2_PAIRS
		bool useVector = __builtin_cpu_supports("avx2") && !optd(gpu_verify,false);
		for (uint i = 0; useVector && i < GetSeqCount(); ++i)
			useVector = GetSeqLength(i) <= UINT16_MAX;
		for (uint q = 0; useVector && q < PairCount; ++q)
			useVector = GetSparsePost(q).m_VecSize <= UINT16_MAX;
		// The second buffer holds transpose indices and new probabilities
		// in distinct fields. Each entry maps to a source row and offset.
		if (useVector)
			{
			for (uint q = 0; q < PairCount; ++q)
				GetUpdatedSparsePost(q).AllocLX(GetSparsePost(q).m_LY);
#pragma omp parallel num_threads(ThreadCount)
				{
				vector<uint> next;
#pragma omp for schedule(static)
				for (int p = 0; p < int(PairCount); ++p)
					{
					const auto &src = GetSparsePost(p);
					auto &dst = GetUpdatedSparsePost(p);
					dst.m_LX = src.m_LY;
					dst.m_LY = src.m_LX;
					dst.m_VecSize = src.m_Offsets[src.m_LX];
					std::fill_n(dst.m_Offsets, dst.m_LX + 1, 0u);
					for (uint t = 0; t < dst.m_VecSize; ++t)
						++dst.m_Offsets[src.GetCol_Offset(t)+1];
					for (uint i = 1; i <= dst.m_LX; ++i)
						dst.m_Offsets[i] += dst.m_Offsets[i-1];
					next.assign(dst.m_Offsets, dst.m_Offsets+dst.m_LX);
					for (uint i = 0; i < src.m_LX; ++i)
						for (uint t = src.m_Offsets[i]; t < src.m_Offsets[i+1]; ++t)
							dst.SetCol_Offset(next[src.GetCol_Offset(t)]++, (i << 16) | t);
					}
				}
			}
#endif
#pragma omp parallel for schedule(dynamic,1) num_threads(ThreadCount)
		for (int y = n - 1; y > 0; --y)
			{
#ifdef MUSCLE_AVX2_PAIRS
			if (useVector)
				VectorConsistencyForY(*this,uint(y));
			else
#endif
				ConsistencyForY(*this, uint(y));
			Lock();
			done += uint(y);
			if (done > 1)
				ProgressStep(done - 1, PairCount, "Consistency (%u/%u)",
				  Iter + 1, m_ConsistencyIterCount);
			Unlock();
			}
#ifdef MUSCLE_AVX2_PAIRS
		if (useVector)
			{
#pragma omp parallel for num_threads(ThreadCount)
			for (int p = 0; p < int(PairCount); ++p)
				{
				const auto &dst = GetUpdatedSparsePost(p);
				auto &src = GetSparsePost(p);
				for (uint t = 0; t < src.m_VecSize; ++t)
					src.SetProb_Offset(t, dst.GetProb_Offset(t));
				}
			return;
			}
#endif
		swap(m_ptrSparsePosts, m_ptrUpdatedSparsePosts);
		return;
		}

	uint PairCounter = 0;
#pragma omp parallel for num_threads(ThreadCount)
	for (int PairIndex = 0; PairIndex < (int) PairCount; ++PairIndex)
		{
		Lock();
		ProgressStep(PairCounter++, PairCount, "Consistency (%u/%u)",
		  Iter+1, m_ConsistencyIterCount);
		Unlock();

		ConsPair(PairIndex);
		}

	swap(m_ptrSparsePosts, m_ptrUpdatedSparsePosts);
	}
