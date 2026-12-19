using System;
using System.Collections.Generic;
using System.Linq;
using Tensorflow;

namespace FactoryLeadTimePrediction.DeepLearning.D_InjectionAnomaly
{
    public class IqrLabeler // Lot 대표값에 IQR 이상치 판정을 적용하여 abnormal 라벨을 만드는 클래스
    {
        private const double IqrMultiplier = 1.5f;// Q1 - 1.5 * iqr 미만 또는 Q3 + 1.5 * IQR 초과를 이상치로 간주

        private const int MinAbnormalColumns = 4; // 가이드북에서 제시한 한 Lot에서 이상컬럼이 몇개 이상이면 abnormal로 볼 것인지에 대한 기준

        public void Label(List<LotSummary> lots) // 4종 대표값으로 abnormal을 판정하고 합집합 값을 IsAbnormal에 기록하는 메서드
        {
            int n = InjectionCsvLoader.FeatureNames.Length;

            // 대표값 4종 각각에 대해 abnormal lot 번호를 구한다.
            var byMean   = FindAbnormalLots(lots, l => l.Mean,   n, "평균");
            var byMedian = FindAbnormalLots(lots, l => l.Median, n, "중앙값");
            var byQ1     = FindAbnormalLots(lots, l => l.Q1,     n, "Q1");
            var byQ3     = FindAbnormalLots(lots, l => l.Q3,     n, "Q3");

            //합집합
            var union = new HashSet<int>(byMean);
            union.UnionWith(byMedian);
            union.UnionWith(byQ1);
            union.UnionWith(byQ3);

            foreach(var lot in lots)
            {
                lot.IsAbnormal = union.Contains(lot.LotIndex); 
            }

            // ---------- 결과 출력 ----------
            Console.WriteLine();
            Console.WriteLine("---------- 대표값별 abnormal Lot 수 ----------");
            Console.WriteLine($"  평균   : {byMean.Count,3}개");
            Console.WriteLine($"  중앙값 : {byMedian.Count,3}개");
            Console.WriteLine($"  Q1     : {byQ1.Count,3}개");
            Console.WriteLine($"  Q3     : {byQ3.Count,3}개");
            Console.WriteLine($"  ----------------------");
            Console.WriteLine($"  합집합 : {union.Count,3}개  ({union.Count * 100.0 / lots.Count:F1}%)");
            Console.WriteLine($"  normal : {lots.Count - union.Count,3}개  <- 오토인코더 학습에 쓸 데이터");
        }

        private HashSet<int> FindAbnormalLots(List<LotSummary> lots, Func<LotSummary, float[]> selector, int featureCount, string label) // 대표값 1종에대해 컬럼별 IQR 이상치를 세어 4개 이상인 Lot를 찾는 메서드
        {
            var abnormalCount = new int[lots.Count]; // Lot별로 몇개 컬럼이 이상인지 세어서 저장

            for(int c = 0; c < featureCount; c++)
            {
                var column =lots.Select(l => selector(l)[c]).ToArray();
                var (lower, upper) = ComputeBounds(column); // 경계를 컬럼 전체에서 구한다. -> 381개 lot의 해당 컬럼 값 분포에서 q1, q3을 구한다. 즉, 다른 lot와 비교하여 이 lot가 튀는지를 확인하기 위함.

                for(int i=0; i<lots.Count; i++)
                {
                    if(column[i] < lower || column[i] > upper)
                    {
                        abnormalCount[i]++;
                    }
                }
            }

            var result = new HashSet<int>();

                for(int i=0; i<lots.Count; i++)
                {
                    if(abnormalCount[i] >= MinAbnormalColumns)
                    {
                        result.Add(lots[i].LotIndex);
                    }
                }
                return result;
        }

        private (float lower, float upper) ComputeBounds(float[] values)// IQR 경계를 계산하는 메서드
        {
            var sorted = (float[])values.Clone();
            Array.Sort(sorted); // 원본을 정렬하면 호출한 쪽의 인덱스 대응이 꺠지니까, clone으로 복사본을 만들어서 정렬한다,

            float q1 = Percentile(sorted, 0.25);
            float q3 = Percentile(sorted, 0.75);
            float iqr = q3 - q1;
            
            return ((float)(q1 - iqr * IqrMultiplier), (float)(q3 + iqr *IqrMultiplier));
        }

        private float Percentile(float[] sorted, double p)// 1단계 로더와 동일한 선형보간을 수행하는 메서드
        {
            if(sorted.Length == 1)
            {
                return sorted[0];
            }

            double pos = (sorted.Length - 1) * p;
            int lo = (int)Math.Floor(pos);
            int hi = (int)Math.Ceiling(pos);

            if(lo == hi)
            {
                return sorted[lo];
            }

            return (float)(sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)); // InjectionCsvLoader에 같은 메서드를 구현해 두었으나, 책임분리를 위해 별도로 작성.

        }

        public void PrintColumnContribution(List<LotSummary> lots)// 어느 변수가 abnormal 판정을 주도하는지 터미널에 표시하는 메서드
        {
            System.Console.WriteLine();
            System.Console.WriteLine("==========컬럼별 이상치 발생 횟수(평균값 기준)");

            int n = InjectionCsvLoader.FeatureNames.Length;
            var hits = new (string name, int count)[n];

            for(int c = 0; c < n; c++)
            {
                var column =  lots.Select(l => l.Mean[c]).ToArray();
                var (lower, upper) = ComputeBounds(column);
                int cnt = column.Count(v => v < lower || v > upper);
                hits[c] = (InjectionCsvLoader.FeatureNames[c], cnt);
            }
                foreach(var (name, count) in hits.OrderByDescending(h => h.count).Take(10))
                {
                    System.Console.WriteLine($" {name, -30} {count, 4}개 Lot ({count * 100.0f / lots.Count:F1}%)");
                }


            
                Console.WriteLine($"  ...");
                Console.WriteLine($"  * 특정 변수가 압도적으로 많으면 그 변수가 라벨을 지배한다는 뜻이다.");
        }
    }
}