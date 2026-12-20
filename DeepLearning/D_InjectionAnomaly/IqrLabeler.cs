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

            // foreach(var lot in lots)
            // {
            //     lot.IsAbnormal = union.Contains(lot.LotIndex); 
            // }

            foreach(var lot in lots)
            {
                lot.IsAbnormal       = union.Contains(lot.LotIndex);
                lot.AbnormalByMean   = byMean.Contains(lot.LotIndex);
                lot.AbnormalByMedian = byMedian.Contains(lot.LotIndex);
                lot.AbnormalByQ1     = byQ1.Contains(lot.LotIndex);
                lot.AbnormalByQ3     = byQ3.Contains(lot.LotIndex);
                // HashSet.Contains는 O(1)이므로 381회 × 4 = 1,524회여도 비용은 무시할 수준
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

            // ---------- 라벨 출처 분석 ----------
            Console.WriteLine();
            Console.WriteLine("---------- abnormal 50개의 라벨 출처 ----------");

            int all4   = lots.Count(l => l.AbnormalByMean && l.AbnormalByMedian && l.AbnormalByQ1 && l.AbnormalByQ3);
            int noMean = lots.Count(l => l.IsAbnormal && !l.AbnormalByMean);
            int only1  = lots.Count(l => l.IsAbnormal &&
                (new[]{ l.AbnormalByMean, l.AbnormalByMedian, l.AbnormalByQ1, l.AbnormalByQ3 }.Count(b => b) == 1));

            Console.WriteLine($"  4종 모두에서 abnormal     : {all4,3}개  <- 확실한 이상");
            Console.WriteLine($"  1종에서만 abnormal        : {only1,3}개  <- 근거가 약함");
            Console.WriteLine($"  평균 기준으로는 normal    : {noMean,3}개  <- ★ 평균 입력 모델이 못 잡을 후보");
            /*
                3단계 모델은 '평균 23차원'만 본다.
                평균 기준으로 normal인 Lot을 abnormal이라 하고 찾으라 하면, 모델에게는 보이지 않는 이상을 찾으라는 요구가 된다.
                이 값이 FN 7개와 비슷하면 원인 규명 완료.
            */


            // ---------- 라벨 보정 : 운전 조건 변경 구간 ----------
            foreach (var lot in lots.Where(l => l.LotIndex >= 210 && l.LotIndex <= 217))
                lot.IsAbnormal = false;
            Console.WriteLine($"  [보정] Lot 210~217 8개를 normal로 재분류 (계량 조건 변경 구간)");
            /*
            근거는 Diagnose_CompareSegments 출력
                - 위치 계열 5개 변수가 +2.5~2.8 시그마로 일관되게 평행 이동 (물리적으로 정합)
                - Lot 내부 산포비 0.48 (normal의 절반, 열화라면 1.5 이상이어야 함)
                - 배럴 온도 등 나머지 18개 변수는 정상 범위
              -> 설비 이상이 아니라 계량 조건 변경으로 판단한다.

             이 보정은 '성능을 올리려고' 하는 것이 아니라 '라벨이 틀렸으므로' 하는 것이다.
              순서를 뒤집으면 데이터 조작이 된다. 근거를 먼저 확보했기에 정당하다.
            */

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