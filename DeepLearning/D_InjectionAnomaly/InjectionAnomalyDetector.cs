using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace FactoryLeadTimePrediction.DeepLearning.D_InjectionAnomaly
{
    public class InjectionAnomalyDetector// 사출성형 예지보전 실습의 메인 실행 클래스
    {
        private static InjectionAnomalyDetector? _instance;
        public static InjectionAnomalyDetector Instance() => _instance ??= new InjectionAnomalyDetector();

        private const string CsvPath = @"C:\GitHubClone\FactoryLeadTimePrediction\data\InjectionAnomaly_AutoEncoder\InjectionMolding_Raw_Data.csv";

        public void Step1_LoadAndSummarize()// 1단계 : csv 로딩 및 Lot 분리, 대표값 추출, 검산
        {
            Console.WriteLine("========== [사출성형 이상탐지] 1단계 : 데이터 요약 ==========");

            var loader = new InjectionCsvLoader();

            // 로딩 및 Lot 분리
            var allLots = loader.LoadAndSummarize(CsvPath);
            System.Console.WriteLine();
            System.Console.WriteLine($"  전체 Lot 수 : {allLots.Count}개   (기대 : 407)");

            var lots = loader.FilterByShotCount(allLots);
            System.Console.WriteLine($"  분석용 Lot  : {lots.Count}개   (기대 : 381)"); // 381은 가이드북에서 명시한 숫자로, 이 숫자가 다르면 Lot 분리 규칙(No_Shot==0)이나 필터 기준이 틀린 것

            if (lots.Count != 381)
            {
                Console.WriteLine();
                Console.WriteLine("   기대값 381과 다릅니다");

            }

            // Lot 크기 분포
            Console.WriteLine();
            Console.WriteLine("---------- Lot 크기 분포 ----------");
            var counts = lots.Select(l => l.ShotCount).OrderBy(x => x).ToArray();
            Console.WriteLine($"  최소 {counts.First():N0} / 최대 {counts.Last():N0} / " + $"평균 {counts.Average():N0} / 중앙값 {counts[counts.Length / 2]:N0}");
            Console.WriteLine($"  총 shot : {counts.Sum():N0}   (원본 1,030,635 중 필터 후)");

            // Lot 크기가 148 ~ 15, 108로 100배 차이 난다는 점에 주의
            // - Lot마다 shot 수가 크게 다르므로, 대표값의 신뢰도도 다르다

            // 컬럼별 통계
            Console.WriteLine();
            Console.WriteLine("---------- 컬럼별 통계 (Lot 평균값 기준) ----------");
            Console.WriteLine($"  {"변수", -30} {"최소", 12} {"최대", 12} {"평균", 12} {"표준편차", 10}");
            Console.WriteLine("  " + new string('-', 80));

            var zeroVariance =  new List<string>();

            for(int c = 0; c <InjectionCsvLoader.FeatureNames.Length; c++)
            {
                var col = lots.Select(l => l.Mean[c]).ToArray();
                float min = col.Min(), max = col.Max();
                double avg = col.Average();
                double std = Math.Sqrt(col.Select(v => Math.Pow(v - avg, 2)).Sum() / col.Length);

                Console.WriteLine($"  {InjectionCsvLoader.FeatureNames[c],-30} " + $"{min,12:F2} {max,12:F2} {avg,12:F2} {std,10:F4}");

                if (std < 1e-6) zeroVariance.Add(InjectionCsvLoader.FeatureNames[c]);
            }

            if (zeroVariance.Count > 0)
            {
                Console.WriteLine();
                Console.WriteLine($"    분산이 0인 변수 {zeroVariance.Count}개 : {string.Join(", ", zeroVariance)}");
                Console.WriteLine("     모든 Lot에서 같은 값이므로 정보가 없다. 2단계에서 제외를 검토할 것.");
                /*
                분산 0 변수를 찾아내는 이유
                    - 값이 항상 같으면 IQR이 0이 되어 이상치 판정이 무의미해진다.  (Q1 == Q3 이면 모든 값이 '경계 밖'이거나 '안'이 되어버린다)
                    - 오토인코더 입력으로도 쓸모가 없다. 정규화 시 0으로 나누는 문제도 생긴다.

                */
            }

            // 대표값 4종 비교
            Console.WriteLine();
            Console.WriteLine("---------- 대표값 4종 비교 (Lot 0, 앞 5개 변수) ----------");
            var first = lots[0];
            Console.WriteLine($"  {"변수",-30} {"평균",10} {"중앙값",10} {"Q1",10} {"Q3",10}");
            Console.WriteLine("  " + new string('-', 74));
            for (int c = 0; c < Math.Min(5, InjectionCsvLoader.FeatureNames.Length); c++)
            {
                Console.WriteLine($"  {InjectionCsvLoader.FeatureNames[c],-30} " +
                                  $"{first.Mean[c],10:F2} {first.Median[c],10:F2} " +
                                  $"{first.Q1[c],10:F2} {first.Q3[c],10:F2}");
            }
            Console.WriteLine($"  * Q1 <= 중앙값 <= Q3 순서가 지켜져야 정상이다(백분위수 계산 검산).");

            Console.WriteLine();
            Console.WriteLine("========== [1단계] 완료 ==========");
            Console.WriteLine();
            Console.WriteLine("다음 : 2단계 IQR 라벨링");
            Console.WriteLine("       대표값 4종 각각에서 이상치 컬럼이 4개 이상인 Lot을 abnormal로 판정하고,");
            Console.WriteLine("       4종의 합집합을 최종 라벨로 삼는다.");

        }

        public void Step2_Label() // iqr 기반 abnormal 라벨 생성 메서드
        {
            System.Console.WriteLine("==========[사출성형 이상탐지] 2단계 : IQR 라벨링 ==========");

            //요약 데이터 로드를 위해 1단계 재실행
            var loader = new InjectionCsvLoader();
            var lots = loader.FilterByShotCount(loader.LoadAndSummarize(CsvPath));
            System.Console.WriteLine($" 분석용 Lot : {lots.Count}개"); // 매번 csv를 다시 읽는 비용이 있긴 하나, 중간 파일을 캐시로 저장하고 읽을 떄 매번 최신 캐시인지를 관리해야 해서 휴먼에러 발생 가능성이 생김

            //라벨링
            var labeler = new IqrLabeler();
            labeler.Label(lots);
            labeler.PrintColumnContribution(lots);

            //abnormal lot 목록
            var abnormal = lots.Where(l => l.IsAbnormal).ToList();
            System.Console.WriteLine();
            System.Console.WriteLine($"---------- abnormal lots 번호 ({abnormal.Count}개)----------");
            System.Console.WriteLine("  " + string.Join(", ", abnormal.Select(i => i.LotIndex)));

            // 검산(abnormal lot의 크기 편향 확인)
            System.Console.WriteLine();
            System.Console.WriteLine($"---------- abnormal lot의 shot 수 분포----------");
            var abnShots = abnormal.Select(l => l.ShotCount).ToArray();
            var norShots = lots.Where(l => !l.IsAbnormal).Select(l=>l.ShotCount).ToArray();

            Console.WriteLine($"  abnormal : 평균 {abnShots.Average(),8:N0} shot  (최소 {abnShots.Min():N0} / 최대 {abnShots.Max():N0})");
            Console.WriteLine($"  normal   : 평균 {norShots.Average(),8:N0} shot  (최소 {norShots.Min():N0} / 최대 {norShots.Max():N0})");
            Console.WriteLine($"  * 둘의 평균이 크게 다르면, 'Lot 크기'가 라벨에 영향을 준 것이다.");
            Console.WriteLine($"    shot이 적은 Lot 대표값이 불안정해 쉽게 튄다. 설비 이상과는 다른 문제다.");
            /*
            lot 크기가 148 ~ 15108로 100배 차이가 났는데, shot 148개로 구한 평균은 15108개로 구한 평균보다 훨씬 불안정할 것
            -> 만약 abnormal이 작은 lot에 몰려있다면, 이는 설비 이상으로 인한 것이 아니라 통계적 불안정으로 인한 것일 것.

            */
            Console.WriteLine();
            Console.WriteLine("========== [2단계] 완료 ==========");
            Console.WriteLine();
            Console.WriteLine("다음 : 3단계 오토인코더");
            Console.WriteLine("       normal Lot만으로 학습 -> 복원오차 임계값 설정 -> abnormal 탐지 평가");
        }
    }
}