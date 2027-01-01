#include "muscle.h"
#include "mpcflat.h"

// All active cells are overwritten before use. Discard the old contents
// on growth so that even a large traceback matrix need not be copied.
template<class T>
static T *ProfileBuffer(vector<T> &buf, size_t count)
	{
	if (buf.size() < count)
		{
		buf.clear();
		buf.resize(count);
		}
	return buf.data();
	}

MultiSequence *MPCFlat::AlignAlns(const MultiSequence &MSA1,
  const MultiSequence &MSA2, float *ptrScore)
	{
	const uint SeqCount1 = MSA1.GetSeqCount();
	const uint SeqCount2 = MSA2.GetSeqCount();

	const uint ColCount1 = MSA1.GetColCount();
	const uint ColCount2 = MSA2.GetColCount();

	// BuildPost uses m_Weights per sequence (see MPCFlat::Run: ClustalWeights, currently
	// overridden to 1). Paths such as -profalign skip Run() and never fill m_Weights.
	const uint SeqCount = GetSeqCount();
	if (SIZE(m_Weights) != SeqCount)
		m_Weights.assign(SeqCount, 1.0f);

	const bool reuse = UseExactProteinPath();
	float *Post = reuse ? ProfileBuffer(m_Profile.post, GetPostSize(ColCount1, ColCount2))
	  : AllocPost(ColCount1, ColCount2);
	BuildPost(MSA1, MSA2, Post);

	float *DPRows = reuse ? ProfileBuffer(m_Profile.rows, GetDPRowsSize(ColCount1, ColCount2))
	  : AllocDPRows(ColCount1, ColCount2);
	char *TB = reuse ? ProfileBuffer(m_Profile.traceback, GetTBSize(ColCount1, ColCount2))
	  : AllocTB(ColCount1, ColCount2);

	string Path;
	float Score = CalcAlnFlat(Post, ColCount1, ColCount2, DPRows, TB, Path);
	if (ptrScore != 0)
		*ptrScore = Score;
	if (!reuse)
		{
		myfree(Post);
		myfree(DPRows);
		myfree(TB);
		}

	MultiSequence *result = new MultiSequence();
	for (uint SeqIndex1 = 0; SeqIndex1 < SeqCount1; ++SeqIndex1)
		{
		const Sequence *InputRow = MSA1.GetSequence(SeqIndex1);
		Sequence *AlignedRow = InputRow->AddGapsPath(Path, 'X');
		result->AddSequence(AlignedRow, true);
		}

	for (uint SeqIndex2 = 0; SeqIndex2 < SeqCount2; ++SeqIndex2)
		{
		const Sequence *InputRow = MSA2.GetSequence(SeqIndex2);
		Sequence *AlignedRow = InputRow->AddGapsPath(Path, 'Y');
		result->AddSequence(AlignedRow, true);
		}

	return result;
	}
