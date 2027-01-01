#include "muscle.h"
#include "mpcflat.h"

#define TRACE	0

// Builds a posterior probability matrix needed to align a pair
// of alignments.  Mathematically, the returned matrix M is
// defined as follows:
//    M[i,j] =     sum          sum      f(s,t,i,j)
//             s in align1  t in align2
// where
//                  [  P(s[i] <--> t[j])
//                  [       if s[i] is a letter in the ith column of align1 and
//                  [          t[j] is a letter in the jth column of align2
//    f(s,t,i,j) =  [
//                  [  0    otherwise
//
void MPCFlat::BuildPost(const MultiSequence &MSA1, const MultiSequence &MSA2,
  float *Post)
	{
	const uint SeqCount1 = MSA1.GetSeqCount();
	const uint SeqCount2 = MSA2.GetSeqCount();

	const uint ColCount1 = MSA1.GetColCount();
	const uint ColCount2 = MSA2.GetColCount();

	// Split by output rows. Each cell sees its original sequence-pair
	// addition order. Only different cells can run simultaneously.
	if (UseExactProteinPath())
		{
		const uint n = GetSeqCount();
		auto &columns = m_Profile.columns;
		auto &xs = m_Profile.xs;
		auto &ys = m_Profile.ys;
		columns.resize(n);
		xs.resize(SeqCount1);
		ys.resize(SeqCount2);
		for (uint a = 0; a < SeqCount1; ++a)
			{
			auto seq = MSA1.GetSequence(a);
			xs[a] = GetMyInputSeqIndex(seq->m_Label);
			seq->GetPosToCol(columns[xs[a]]);
			}
		for (uint b = 0; b < SeqCount2; ++b)
			{
			auto seq = MSA2.GetSequence(b);
			ys[b] = GetMyInputSeqIndex(seq->m_Label);
			seq->GetPosToCol(columns[ys[b]]);
			}
		const unsigned workers = GetRequestedThreadCount();
#pragma omp parallel num_threads(workers) if(size_t(SeqCount1)*SeqCount2 >= workers)
			{
			const uint t = omp_get_thread_num(), nt = omp_get_num_threads();
			const uint first = uint(size_t(t)*ColCount1/nt);
			const uint last = uint(size_t(t+1)*ColCount1/nt);
			std::fill(Post + size_t(first)*ColCount2, Post + size_t(last)*ColCount2, 0.0f);
			for (uint a = 0; a < SeqCount1; ++a)
				{
				const uint x = xs[a];
				const auto &cols = columns[x];
				const uint begin = uint(lower_bound(cols.begin(), cols.end(), first) - cols.begin());
				const uint end = uint(lower_bound(cols.begin()+begin, cols.end(), last) - cols.begin());
				if (begin == end) continue;
				for (uint b = 0; b < SeqCount2; ++b)
					{
					const uint y = ys[b];
					assert(x < n && y < n && x != y);
					const uint lo = min(x,y), hi = max(x,y);
					const uint pair = uint(uint64(lo)*(2ull*n-lo-1)/2 + hi-lo-1);
					const auto &mx = x < y ? *(*m_ptrSparsePosts)[pair] : *(*m_ptrUpdatedSparsePosts)[pair];
					const auto &other = columns[y];
					// Standalone Run assigns unit weights on both backends.
					for (uint k = begin; k < end; ++k)
						{
						float *row = Post + size_t(cols[k])*ColCount2;
						for (uint p = mx.m_Offsets[k]; p < mx.m_Offsets[k+1]; ++p)
							row[other[mx.GetCol_Offset(p)]] += mx.GetProb_Offset(p);
						}
					}
				}
			}
		return;
		}

	std::fill_n(Post, size_t(ColCount1)*ColCount2, 0.0f);
// for each s in MSA1
	vector<uint> PosToCol1;
	vector<uint> PosToCol2;
	for (uint SeqIndex1 = 0; SeqIndex1 < SeqCount1; ++SeqIndex1)
		{
		const Sequence *Seq1 = MSA1.GetSequence(SeqIndex1);
		uint SMI_1 = GetMyInputSeqIndex(Seq1->m_Label);
		asserta(SMI_1 != UINT_MAX);
		const float w1 = m_Weights[SeqIndex1];

		Seq1->GetPosToCol(PosToCol1);

	// for each t in MSA2
		for (uint SeqIndex2 = 0; SeqIndex2 < SeqCount2; SeqIndex2++)
			{
			const Sequence *Seq2 = MSA2.GetSequence(SeqIndex2);
			uint SMI_2 = GetMyInputSeqIndex(Seq2->m_Label);
			asserta(SMI_2 != UINT_MAX);
			asserta(SMI_1 != SMI_2);
			const float w2 = m_Weights[SeqIndex2];

			Seq2->GetPosToCol(PosToCol2);

			if (SMI_1 < SMI_2)
				{
				uint PairIndex = GetPairIndex(SMI_1, SMI_2);
				const MySparseMx &Mx = GetSparsePost(PairIndex);
				const uint LX = Mx.GetLX();
				const uint LY = Mx.GetLY();
				assert(SIZE(PosToCol1) == LX);
				assert(SIZE(PosToCol2) == LY);
				for (uint i = 0; i < LX; ++i)
					{
					uint Col1 = PosToCol1[i];
					uint Offset = Mx.GetOffset(i);
					uint Size = Mx.GetSize(i);
					for (uint k = 0; k < Size; ++k)
						{
						float P = Mx.GetProb_Offset(Offset);
						uint j = Mx.GetCol_Offset(Offset);
						++Offset;
						uint Col2 = PosToCol2[j];
						Post[Col1*ColCount2 + Col2] += w1*w2*P;
						}
					}
				}
			else
				{
				uint PairIndex = GetPairIndex(SMI_2, SMI_1);
				const MySparseMx &Mx = GetSparsePost(PairIndex);
				const uint LX = Mx.GetLX();
				const uint LY = Mx.GetLY();
				assert(SIZE(PosToCol2) == LX);
				assert(SIZE(PosToCol1) == LY);
				for (uint i = 0; i < LX; ++i)
					{
					uint Col2 = PosToCol2[i];
					uint Offset = Mx.GetOffset(i);
					uint Size = Mx.GetSize(i);
					for (uint k = 0; k < Size; ++k)
						{
						float P = Mx.GetProb_Offset(Offset);
						uint j = Mx.GetCol_Offset(Offset);
						++Offset;
						uint Col1 = PosToCol1[j];
						Post[Col1*ColCount2 + Col2] += w1*w2*P;
						}
					}
				}
			}
		}
#if 0//TRACE
	LogFlatMx("MSAPost", Post, ColCount1, ColCount2);
#endif
	}
