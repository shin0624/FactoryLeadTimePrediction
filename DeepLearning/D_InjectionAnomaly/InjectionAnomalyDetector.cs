using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Tensorflow;
using TorchSharp;
using static TorchSharp.torch;
using TorchTensor = TorchSharp.torch.Tensor;

namespace FactoryLeadTimePrediction.DeepLearning.D_InjectionAnomaly
{
    public class InjectionAnomalyDetector// 사출성형 예지보전 실습의 메인 실행 클래스
    {
        private static InjectionAnomalyDetector? _instance;
        public static InjectionAnomalyDetector Instance() => _instance ??= new InjectionAnomalyDetector();

        private const string CsvPath = @"C:\GitHubClone\FactoryLeadTimePrediction\data\InjectionAnomaly_AutoEncoder\InjectionMolding_Raw_Data.csv";

        //오토인코더 상수
        private const int Epochs = 150;
        private const int BatchSize = 30;
        private const double LearningRate = 0.01;
        private const int Patience = 8;//모델 학습 시 과적합을 막기 위해 사용하는 조기 종료(Early Stopping) 기법의 핵심 설정값 => 학습 과정에서 검증 손실(Validation Loss)이나 성능 지표가 더 이상 개선되지 않더라도, 즉시 학습을 멈추지 않고 지정된 에포크 수만큼 추가로 기다려 주는 횟수
        //patience = 10으로 설정하면, 모델 성능이 최고점을 찍은 후 10번의 에포크 동안 개선이 없을 때 학습을 종료
        private const double ThresholdSigma = 1.5; // 임계값 = mean + 1.5 * std
        private const int KFolds = 5;
        private const int Seed = 42;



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

        // 3단계 : 오토인코더
        public void Step3_TrainAutoEncoder()
        {
            Console.WriteLine("========== [사출성형 이상탐지] 3단계 : 오토인코더 ==========");

            torch.manual_seed(Seed);
            var device = torch.CPU;

            // 데이터 준비
            var loader = new InjectionCsvLoader();
            var lots = loader.FilterByShotCount(loader.LoadAndSummarize(CsvPath));
            new IqrLabeler().Label(lots); // 4종 대표값으로 abnormal을 판정하고 합집합 값을 IsAbnormal에 기록

            var normalData = lots.Where(l => !l.IsAbnormal).Select(l => l.Mean).ToList(); // 노멀데이터들 중 평균값
            var abnormalData = lots.Where(l => l.IsAbnormal).Select(l => l.Mean).ToList(); // 비정상 데이터 중 평균

            var abnormalLots = lots.Where(l => l.IsAbnormal).ToList();// abnormScaled와 같은 순서. Where는 순서를 보존하므로 인덱스가 1:1 대응

            System.Console.WriteLine();
            System.Console.WriteLine($" normal      {normalData.Count}개 <- 학습 + 교차 검증");
            System.Console.WriteLine($" abnormal    {abnormalData.Count}개 <- 평가 전용(학습에 사용X)");
            /*
            평균값(Mean)만 입력으로 쓴다
                - 가이드북 코드의 df_Y_scaler가 어느 대표값인지 명시되어 있지 않다.
                - 평균이 가장 자연스럽고, 4종을 모두 이어붙인 92차원은 나중에 시도할 수 있다.
                - 어느 쪽이든 '한 가지로 고정'하는 것이 중요하다. 섞으면 비교가 불가능해진다.
            */

            // 정규화
            var scaler = new MinMaxScaler();
            scaler.Fit(normalData); // normalData만 Fit하고, abnormalData는 Transform
            
            var normScaled = scaler.Transform(normalData);
            var abnormScaled = scaler.Transform(abnormalData);

            int inputDim = InjectionCsvLoader.FeatureNames.Length;
            System.Console.WriteLine($" 입력 차원 : {inputDim}");

            // 5-Fold 교차 검증
            System.Console.WriteLine();
            System.Console.WriteLine($"=========={KFolds}-Fold 교차검증==========");

            var rng = new Random(Seed);
            var shuffled = normScaled.OrderBy(_ => rng.Next()).ToList(); // 음수가 아닌 랜덤 정수로 정렬(셔플)
            /*
            Fold를 나누기 전에 셔플 하는 이유
            - Lot 번호는 시간순이고, 2단계에서 abnormal이 356 ~ 380 구간에 몰려 있음을 확인하였기에, normal도 시간적 경향이 있을 수 있기 때문
            - 셔플 없이 순서대로 자르면 특정 폴드가 특정 시기에 치우지게 될 수 있음
            - 가이드북이 KFold(shuffle = true)를 사용하였기에 따르나, 시계열 누출을 허용하는 선택이기도 함. 실제 운영 현장에서는 과거 데이터를 학습하여 미래를 예측해야 하므로, 시간순 분할이 더 맞는 듯
            */

            int foldSize = shuffled.Count / KFolds;
            long tpSum = 0, fnSum = 0, fpSum = 0, tnSum = 0;
            var accList = new List<double>();

            for(int fold = 0; fold < KFolds; fold++)
            {
                int start = fold * foldSize;
                int end = (fold == KFolds - 1) ? shuffled.Count : start + foldSize; // 마지막 폴드가 나머지를 모두 가져간다. 331 / 5 = 66.2이므로 끝수가 생김

                var testFold = shuffled.Skip(start).Take(end - start).ToList();
                var trainFold = shuffled.Take(start).Concat(shuffled.Skip(end)).ToList();

                var (tp, fn, fp, tn) = RunOnFold(fold, trainFold, testFold, abnormScaled, inputDim, device, abnormalLots);

                tpSum += tp;
                fnSum += fn;
                fpSum += fp;
                tnSum += tn;

                accList.Add((double)(tp + tn) / (tp + fn + fp + tn));
            }

            // 종합 결과
            PrintMetrics("5-Fold 합산", tpSum, fnSum, fpSum, tnSum);

            double mean = accList.Average(); // 평균
            double std = Math.Sqrt(accList.Select(a => (a - mean) * (a - mean)).Sum() / accList.Count); // 표준편차

            Console.WriteLine($"  폴드별 Accuracy 표준편차 : {std:F4}");
            Console.WriteLine($"  * 표준편차가 크면 폴드마다 결과가 들쭉날쭉하다는 뜻이다.");
            Console.WriteLine($"    331개라는 적은 데이터에서는 어느 정도 흔들림이 정상이다.");

            Console.WriteLine();
            Console.WriteLine("========== [3단계] 완료 ==========");


        }

        private (long tp, long fn, long fp, long tn) RunOnFold(int fold, List<float[]> trainData, List<float[]> testNormal, List<float[]> testAbnormal, int inputDim, Device device, List<LotSummary> abnormalLots)
        {
            var model = new AutoEncoderModel(inputDim);
            
            model.to(device);

            var foldRng = new Random(Seed + fold); //폴드마다 다른 시드를 쓰되, 실행 간에는 동일해지도록 재현성을 확보


            if(fold == 0)
            {
                System.Console.WriteLine($" 학습 가능 파라미터 : {model.CountTrainableParameters():N0} (기대 : 1,574)");
            }
                var optimizer = torch.optim.Adam(model.parameters(), lr : LearningRate);
                var lossFn = torch.nn.MSELoss();
                /*
                MSELoss를 쓰는 이유
                - 오토인코더는 입력을 얼마나 잘 복원했는가를 측정하므로, 회귀 손실을 사용
                - 분류의 CrossEntropyLoss와 달리 라벨이 필요 없고, 정답이 자기 자신임.
                - 아래 Fit 호출에서 입력과 타깃에 같은 텐서를 넣는 것이 그 의미임. 
                */
            
            // 학습/검증 분할
            int valCount = Math.Max(1, (int)(trainData.Count * 0.2));
            var valSet = trainData.Take(valCount).ToList();
            var trainSet = trainData.Skip(valCount).ToList();

            var trainTensor = ToTensor(trainSet, device);
            var valTensor = ToTensor(valSet, device);

            // 학습 루프
            double bestValLoss = double.MaxValue;
            int nolmprove = 0;

            for(int epoch = 0; epoch < Epochs; epoch++)
            {
                model.train(); // Dropout 활성화

                //미니배치
                var indices = Enumerable.Range(0, trainSet.Count).OrderBy(_ => foldRng.Next()).ToArray();

                for(int b = 0; b < indices.Length; b+=BatchSize)
                {
                    using var scope = torch.NewDisposeScope();// 이게 없으면 네이티브 텐서가 쌓여 메모리가 불어난다.

                    var batchIdx = indices.Skip(b).Take(BatchSize).ToArray();
                    var batch = trainTensor.index_select(0, torch.tensor(batchIdx.Select(i => (long)i).ToArray()));

                    optimizer.zero_grad(); // 그라디언트는 누적
                    var output = model.forward(batch);
                    var loss = lossFn.forward(output, batch); // 타깃은 입력 자신으로
                    
                    loss.backward();
                    optimizer.step();
                }

                // 검증
                model.eval(); // Dropout 비활성화
                double valLoss;
                using (torch.no_grad())
                {
                    var o = model.forward(valTensor);
                    valLoss = lossFn.forward(o, valTensor).ToDouble();
                }

                if(valLoss < bestValLoss - 1e-6)
                {
                    bestValLoss = valLoss;
                    nolmprove = 0;
                }
                else if(++nolmprove >= Patience)
                {
                    System.Console.WriteLine($" Fold{fold} : Epoch {epoch}에서 조기 종료 (val loss {valLoss:F6})");
                    break;
                }
            }

            // 임계값 계산
            model.eval();
            var trainErrors = ComputeErrors(model, trainTensor);
            double errMean = trainErrors.Average();
            double errStd = Math.Sqrt(trainErrors.Select(e => (e -  errMean) * (e - errMean)).Sum() / trainErrors.Length);
            double threshold = errMean + ThresholdSigma * errStd;
            /*
                임계값을 학습 데이터의 복원 오차 분포에서 정하는 이유
                - abnormal 라벨을 보지 않고 임계값을 정한다.(실제 운영에서는 라벨이 없기 때문)
                - mean + 1.5 * std는 정상 데이터 중 상위 약 6~7%를 이상으로 오판하겠다는 의미(정규분포 가정시)
                - 즉, FP를 먼저 정하고 임계값을 역산하는 구조
                - 1.5를 키우면 보수적(FP는 내려가고 FN은 올라감), 줄이면 민감(FP는 올라가고 FN은 내려감)
            */

            // 평가
            var normalErrors = ComputeErrors(model, ToTensor(testNormal, device));
            var abnormalErrors = ComputeErrors(model, ToTensor(testAbnormal, device));

            long fp = normalErrors.Count(e => e > threshold); // 정상인데 이상이라 판정
            long tn = normalErrors.Length - fp;
            long tp = abnormalErrors.Count  (e => e > threshold); // 이상을 이상이라 판정
            long fn = abnormalErrors.Length - tp;
            /*
            abnormal을 Positive로 잡아야 함
            - 예지보전 관심사는 이상을 찾아내는 것이기 때문
            - 가이드북은 pos_label = 0 으로 normal을 Positive로 잡았는데, 그러면 정밀도 98.26%가 "정상 중 실제 정상 비율"이 됨. 
            */

            System.Console.WriteLine($" Fold{fold} : 임계값 {threshold:F6}  " + $"TP {tp} FN {fn} FP {fp} TN {tn} ");

            // ---------- 진단용 : 복원오차 분포 ----------
            if (fold == 0)   // 폴드 0에서만
            {
                Console.WriteLine();
                Console.WriteLine($"    [진단] 임계값 {threshold:F6}");

                var sortedAbn = abnormalErrors.OrderBy(e => e).ToArray();
                Console.WriteLine($"    abnormal 오차 (작은 순 15개) :");
                Console.WriteLine($"      {string.Join(", ", sortedAbn.Take(15).Select(e => e.ToString("F4")))}");
                /*
                작은 순으로 보는 이유
                    - 큰 값들은 어차피 다 잡힌다. 놓치는 것은 '작은 쪽'이다.
                    - 임계값 근처에 몇 개가 몰려 있는지, 아니면 뚝 떨어져 있는지를 본다.
                      몰려 있으면 임계값 조정으로 개선 가능.
                      뚝 떨어져 있으면 라벨 자체가 의심스럽다는 뜻이다.
                */

                var sortedNor = normalErrors.OrderByDescending(e => e).ToArray();
                Console.WriteLine($"    normal 오차 (큰 순 15개) :");
                Console.WriteLine($"      {string.Join(", ", sortedNor.Take(15).Select(e => e.ToString("F4")))}");
                // normal 중 큰 쪽이 FP 후보다. abnormal의 작은 쪽과 겹치는 구간이 곧 분리 불가 영역.

                Console.WriteLine($"    normal   중앙값 {normalErrors.OrderBy(e => e).ElementAt(normalErrors.Length / 2):F4}");
                Console.WriteLine($"    abnormal 중앙값 {sortedAbn[sortedAbn.Length / 2]:F4}");
                // 두 중앙값의 비율이 '분리도'다. 10배 이상이면 충분히 갈라진 것.

                Console.WriteLine();

                 // ---------- FN의 정체 ----------
                Console.WriteLine($"    [FN 분석] 놓친 abnormal Lot들");
                Console.WriteLine($"      {"Lot",5} {"오차",9}  {"평균",4} {"중앙",4} {"Q1",4} {"Q3",4}");

                for (int i = 0; i < abnormalErrors.Length; i++)
                {
                    if (abnormalErrors[i] > threshold) continue;   // 잡은 것은 건너뛴다. FN만 본다.

                    var lot = abnormalLots[i];   // (a)에서 순서를 맞춰 두었기에 인덱스로 찾을 수 있다
                    Console.WriteLine($"      {lot.LotIndex,5} {abnormalErrors[i],9:F4}  " +
                                      $"{(lot.AbnormalByMean ? "O" : "-"),4} " +
                                      $"{(lot.AbnormalByMedian ? "O" : "-"),4} " +
                                      $"{(lot.AbnormalByQ1 ? "O" : "-"),4} " +
                                      $"{(lot.AbnormalByQ3 ? "O" : "-"),4}");
                }
                /*
                이 표에서 읽을 것 두 가지
                    1) '평균' 열이 전부 '-'인가
                       → 그렇다면 라벨-입력 불일치가 확정이다. 모델은 평균만 보는데
                         이상은 평균에 없다. 모델 잘못이 아니다.
                    2) LotIndex가 356~380 구간에 몰려 있는가
                       → 2단계에서 발견한 연속 25개 구간이다. FN이 여기 몰리면
                         '점진적 열화는 대표값 하나로 잡히지 않는다'는 뜻이 된다.
                         이건 예지보전에서 중요한 결론이므로 README에 남길 가치가 있다.
                */
            }


            return (tp, fn, fp, tn);
        }

        private double[] ComputeErrors(AutoEncoderModel model, TorchTensor data) // 각 행의 복원 오차(MSE)를 구하는 메서드
        {
            using(torch.no_grad())
            {
                var output = model.forward(data);
                var diff = output - data;
                var mse = (diff * diff).mean(new long[] { 1 }); // 행별 평균 -> [N]
                
                return mse.data<float>().Select(v => (double)v).ToArray();
                /*
                mean(dim=1)로 행별 평균을 내야 함
                - 전체 평균을 내면 스칼라 하나가 나와 행마다 판정 불가
                - dim = 1은 컬럼 방향(23개 변수)으로 평균한다는 의미로, 결과는 샘플 수만큼의 배열, 각 값이 그 lot의 이상 점수가 됨.
                */
            }
        }

        private TorchTensor ToTensor(List<float[]> data, Device device)
        {
            int rows = data.Count, cols = data[0].Length;
            var flat = new float[rows * cols];

            for(int r = 0; r < rows; r++)
            {
                Array.Copy(data[r], 0, flat, r * cols, cols);
            }
            return torch.tensor(flat, new long[] {rows, cols}).to(device);
        }

        private void PrintMetrics(string title, long tp, long fn, long fp, long tn)
        {
            long total = tp + fn + fp + tn;
            double accuracy = (double)(tp + tn) / total;

            // abnormal 기준 
            double precA = tp + fp > 0 ? (double)tp / (tp + fp) : 0;
            double recA  = tp + fn > 0 ? (double)tp / (tp + fn) : 0;
            double f1A   = precA + recA > 0 ? 2 * precA * recA / (precA + recA) : 0;

            // normal 기준 (가이드북 관점, pos_label=0)
            double precN = tn + fn > 0 ? (double)tn / (tn + fn) : 0;
            double recN  = tn + fp > 0 ? (double)tn / (tn + fp) : 0;
            double f1N   = precN + recN > 0 ? 2 * precN * recN / (precN + recN) : 0;

            Console.WriteLine();
            Console.WriteLine($"---------- {title} ----------");
            Console.WriteLine("  [혼동행렬]           예측:이상    예측:정상");
            Console.WriteLine($"    실제:이상        {tp,8} (TP) {fn,8} (FN) <- 이상 놓침");
            Console.WriteLine($"    실제:정상        {fp,8} (FP) {tn,8} (TN)");
            Console.WriteLine();
            Console.WriteLine($"  Accuracy            : {accuracy,8:P2}");
            Console.WriteLine();
            Console.WriteLine($"  [abnormal 기준]  Precision {precA,7:P2}  Recall {recA,7:P2}  F1 {f1A,7:P2}");
            Console.WriteLine($"  [normal 기준]    Precision {precN,7:P2}  Recall {recN,7:P2}  F1 {f1N,7:P2}");
            Console.WriteLine($"  * 가이드북은 normal 기준(pos_label=0)으로 정밀도 98.26%를 보고했다.");
            Console.WriteLine($"    비교는 [normal 기준] Precision 과 해야 한다.");
        }

        // ==================== 진단 : 구간별 변수 거동 비교 ====================

        public void Diagnose_CompareSegments()
        {
            Console.WriteLine("========== [진단] Lot 구간별 변수 거동 비교 ==========");

            var loader = new InjectionCsvLoader();
            var lots = loader.FilterByShotCount(loader.LoadAndSummarize(CsvPath));
            new IqrLabeler().Label(lots);

            // 비교할 세 집단을 정의한다.
            var normal   = lots.Where(l => !l.IsAbnormal).ToList();                       // 331개, 기준선
            var missed   = lots.Where(l => l.LotIndex >= 210 && l.LotIndex <= 217).ToList(); // 미탐지 블록
            var detected = lots.Where(l => l.LotIndex >= 356 && l.LotIndex <= 380 && l.IsAbnormal).ToList(); // 탐지된 블록
            /*
            왜 이 세 집단인가
                - normal   : 모델이 '정상'으로 학습한 기준. 모든 비교의 원점이다.
                - 210~217  : 복원오차가 normal 중앙값보다도 작았던 구간. 4회 실행 내내 미탐지.
                - 356~380  : 복원오차 2.0 이상으로 전부 탐지된 구간.
              두 abnormal 구간이 normal로부터 '어떻게 다르게' 벗어났는지가 핵심 질문이다.
              같은 방향으로 벗어났다면 라벨 기준의 문제이고,
              다른 방향이라면 두 구간은 물리적으로 다른 현상이다.
            */

            Console.WriteLine();
            Console.WriteLine($"  normal   {normal.Count}개 (기준)");
            Console.WriteLine($"  Lot 210~217  {missed.Count}개  <- 미탐지 블록");
            Console.WriteLine($"  Lot 356~380  {detected.Count}개  <- 탐지된 블록");

            int n = InjectionCsvLoader.FeatureNames.Length;

            // ---------- 변수별 표준화 편차 계산 ----------
            var rows = new List<(string name, double zMissed, double zDetected, double cv)>();

            for (int c = 0; c < n; c++)
            {
                var normalVals = normal.Select(l => l.Mean[c]).ToArray();
                double mu = normalVals.Average();
                double sd = Math.Sqrt(normalVals.Select(v => (v - mu) * (v - mu)).Sum() / normalVals.Length);

                if (sd < 1e-10) continue;   // 분산 0이면 비교 의미가 없다. 1단계에서 없음을 확인했으나 방어.

                double zM = (missed.Average(l => l.Mean[c]) - mu) / sd;
                double zD = detected.Count > 0 ? (detected.Average(l => l.Mean[c]) - mu) / sd : 0;
                /*
                표준화(z-score)를 쓰는 이유
                    - 23개 변수의 단위와 스케일이 전부 다르다(온도 200대, 압력 수십, 시간 한 자리).
                      원시값 차이를 그대로 비교하면 큰 스케일 변수만 눈에 들어온다.
                    - z = (값 - normal평균) / normal표준편차 로 바꾸면
                      "정상 분포 기준으로 몇 시그마 벗어났는가"라는 공통 척도가 된다.
                    - |z| > 2 면 상당히 벗어난 것, |z| > 3 이면 명백한 이탈이다.
                */

                // Lot 내부 산포도 함께 본다. (Q3-Q1)/|Mean| 의 블록 평균.
                double cvM = missed.Average(l =>
                {
                    double m = Math.Abs(l.Mean[c]);
                    return m < 1e-10 ? 0 : (l.Q3[c] - l.Q1[c]) / m;
                });
                double cvN = normal.Average(l =>
                {
                    double m = Math.Abs(l.Mean[c]);
                    return m < 1e-10 ? 0 : (l.Q3[c] - l.Q1[c]) / m;
                });
                double cvRatio = cvN < 1e-10 ? 1 : cvM / cvN;
                /*
                산포비를 같이 보는 이유  ★이것이 '조건 변경 vs 열화'를 가르는 단서다
                    - 계획된 조건 변경이라면 : 값은 이동하되 Lot 내부는 여전히 안정적이다.
                      새 조건에서도 설비가 일정하게 돌기 때문이다. -> 산포비 ≈ 1
                    - 설비 열화라면 : 값이 흔들리고 Lot 내부 산포가 커진다.
                      제어가 안 되기 시작하는 것이 열화의 전형적 신호다. -> 산포비 > 1.5
                */

                rows.Add((InjectionCsvLoader.FeatureNames[c], zM, zD, cvRatio));
            }

            // ---------- 출력 ----------
            Console.WriteLine();
            Console.WriteLine("  (z = normal 평균 대비 몇 시그마 벗어났는가, 산포비 = Lot 내부 산포가 normal의 몇 배인가)");
            Console.WriteLine();
            Console.WriteLine($"  {"변수",-28} {"z(210~217)",12} {"z(356~380)",12} {"산포비",10}");
            Console.WriteLine($"  {new string('-', 64)}");

            foreach (var r in rows.OrderByDescending(r => Math.Abs(r.zMissed)))
            // 210~217이 많이 벗어난 순으로 정렬. 미탐지 원인을 찾는 것이 목적이므로.
            {
                string mark = Math.Abs(r.zMissed) > 2 ? " <<" : "";
                Console.WriteLine($"  {r.name,-28} {r.zMissed,12:F2} {r.zDetected,12:F2} {r.cv,10:F2}{mark}");
            }

            // ---------- 두 구간의 방향 일치도 ----------
            var strong = rows.Where(r => Math.Abs(r.zMissed) > 1.0).ToList();
            int sameDir = strong.Count(r => Math.Sign(r.zMissed) == Math.Sign(r.zDetected) && Math.Abs(r.zDetected) > 1.0);

            Console.WriteLine();
            Console.WriteLine($"  210~217에서 |z|>1 인 변수 : {strong.Count}개");
            Console.WriteLine($"    그중 356~380과 같은 방향 : {sameDir}개");
            Console.WriteLine($"  * 같은 방향이 많으면 두 구간은 같은 현상의 강약 차이다.");
            Console.WriteLine($"    다르면 물리적으로 다른 사건이며, 하나의 모델로 둘 다 잡기 어렵다는 뜻이 된다.");

            double cvAvg = strong.Count > 0 ? strong.Average(r => r.cv) : 1;
            Console.WriteLine();
            Console.WriteLine($"  210~217 평균 산포비 : {cvAvg:F2}");
            Console.WriteLine($"  * 1.0 근처  -> 값만 이동, 내부는 안정 = 운전 조건 변경에 가깝다");
            Console.WriteLine($"  * 1.5 이상  -> 내부 산포 증가 = 설비 열화에 가깝다");

            Console.WriteLine();
            Console.WriteLine("========== [진단] 완료 ==========");
        }

        // ==================== 진단 : 배럴 온도 원시값 ====================

        public void Diagnose_BarrelTemp()
        {
            Console.WriteLine("========== [진단] 배럴 온도 원시값 (센서 이상 가설 검증) ==========");

            var loader = new InjectionCsvLoader();
            var lots = loader.FilterByShotCount(loader.LoadAndSummarize(CsvPath));
            new IqrLabeler().Label(lots);

            // 온도 관련 변수의 컬럼 위치를 이름으로 찾는다. 
            string[] tempNames = { "Barrel_Temp_Z1", "Barrel_Temp_Z2", "Barrel_Temp_Z3", "Barrel_Temp_Z4", "Hopper_Temp" };
            var tempIdx = tempNames
                .Select(nm => Array.IndexOf(InjectionCsvLoader.FeatureNames, nm))
                .ToArray();

            if (tempIdx.Any(i => i < 0))
            {
                Console.WriteLine("  [오류] 온도 컬럼 이름을 찾지 못했다. FeatureNames를 확인할 것.");
                return;
            }
            // 이름이 하나라도 안 맞으면 인덱스 -1이 되어 엉뚱한 값을 찍는다. 먼저 막는다.

            // ---------- (1) 구간별 평균 온도 ----------
            var normal = lots.Where(l => !l.IsAbnormal).ToList();
            var seg356 = lots.Where(l => l.LotIndex >= 356 && l.LotIndex <= 380).ToList();
            var seg210 = lots.Where(l => l.LotIndex >= 210 && l.LotIndex <= 217).ToList();

            Console.WriteLine();
            Console.WriteLine($"  {"변수",-18} {"normal",10} {"210~217",10} {"356~380",10} {"배수",8}");
            Console.WriteLine($"  {new string('-', 60)}");

            for (int k = 0; k < tempIdx.Length; k++)
            {
                int c = tempIdx[k];
                double vN = normal.Average(l => l.Mean[c]);
                double v210 = seg210.Average(l => l.Mean[c]);
                double v356 = seg356.Average(l => l.Mean[c]);
                double ratio = Math.Abs(vN) < 1e-10 ? 0 : v356 / vN;

                Console.WriteLine($"  {tempNames[k],-18} {vN,10:F1} {v210,10:F1} {v356,10:F1} {ratio,8:F2}x");
                /*
                배수를 보는 이유
                    - z 값은 normal 표준편차로 나눈 값이라, 표준편차가 작으면 45시그마도 실제로는 몇 도 차이에 불과할 수 있다. 원시값 배수가 체감에 가깝다.
                    - 사출성형 배럴 온도는 보통 180~280℃ 범위다. 수지 종류에 따라 다르지만 300℃를 크게 넘으면 수지가 탄다(열분해). 운전 조건으로 설정할 수 없는 값이다.
                */
            }

            // ---------- (2) 356~380 구간을 Lot 단위로 ----------
            Console.WriteLine();
            Console.WriteLine($"  ---------- Lot 356~380 상세 (Z2 기준) ----------");
            Console.WriteLine($"  {"Lot",5} {"Z1",8} {"Z2",8} {"Z3",8} {"Z4",8} {"Hopper",8} {"Z2 산포",9}");

            foreach (var lot in seg356.OrderBy(l => l.LotIndex))
            {
                int z2 = tempIdx[1];
                Console.WriteLine($"  {lot.LotIndex,5} " +
                                  $"{lot.Mean[tempIdx[0]],8:F1} {lot.Mean[z2],8:F1} " +
                                  $"{lot.Mean[tempIdx[2]],8:F1} {lot.Mean[tempIdx[3]],8:F1} " +
                                  $"{lot.Mean[tempIdx[4]],8:F1} " +
                                  $"{lot.Q3[z2] - lot.Q1[z2],9:F2}");
                /*
                Lot 단위로 펼쳐 보는 이유  : 여기가 센서 고장 판별의 핵심
                    - 점진적으로 올라가면 실제 가열 변경이거나 히터 열화. 물리적 과정이다.
                    - 특정 Lot에서 계단식으로 튀면  센서 교체/단선/스케일 변경. 사건이다.
                    - Q3-Q1(Lot 내부 산포)이 0에 가까우면  값이 고정되어 있다는 뜻. 센서가 죽어 상수를 출력하거나, 포화되어 최댓값에 붙은 경우다. 실제 가열이라면 온도는 항상 미세하게 흔들린다.
                */
            }

            // ---------- (3) 전체 분포에서의 위치 ----------
            int zc = tempIdx[1];   // Z2
            var allZ2 = lots.Select(l => l.Mean[zc]).OrderBy(v => v).ToArray();

            Console.WriteLine();
            Console.WriteLine($"  ---------- Barrel_Temp_Z2 전체 381 Lot 분포 ----------");
            Console.WriteLine($"    최솟값 {allZ2[0]:F1}");
            Console.WriteLine($"    25%    {allZ2[allZ2.Length / 4]:F1}");
            Console.WriteLine($"    중앙값 {allZ2[allZ2.Length / 2]:F1}");
            Console.WriteLine($"    75%    {allZ2[allZ2.Length * 3 / 4]:F1}");
            Console.WriteLine($"    최댓값 {allZ2[allZ2.Length - 1]:F1}");
            Console.WriteLine($"    normal 표준편차 {Math.Sqrt(normal.Select(l => l.Mean[zc]).Select(v => (v - normal.Average(x => x.Mean[zc])) * (v - normal.Average(x => x.Mean[zc]))).Sum() / normal.Count):F3}");
            /*
            표준편차를 찍는 이유
                - z=45.17이 나왔는데, 표준편차가 0.1℃ 수준이면 실제 차이는 4.5℃에 불과하다. "45 시그마"라는 표현이 과장이 될 수 있으므로 반드시 확인해야 한다.
                - 반대로 표준편차가 2℃대라면 90℃ 차이이고, 이건 명백한 이상이다.
            */

            Console.WriteLine();
            Console.WriteLine("========== [진단] 완료 ==========");
        }
        
    }
}