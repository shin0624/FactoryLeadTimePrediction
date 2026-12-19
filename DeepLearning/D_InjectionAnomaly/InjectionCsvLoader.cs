using System;
using System.Collections.Generic;
using System.Linq;
using System.Globalization;
using System.IO;
using System.Diagnostics;

namespace FactoryLeadTimePrediction.DeepLearning.D_InjectionAnomaly
{
    public class InjectionCsvLoader// 원시데이터 csv를 읽어 lot 단위 요약으로 바꾸는 클래스
    {
        public static readonly string[] FeatureNames =
        {
            "Machine_Cycle_Time", "Cycle_Time",
            "Barrel_Temp_Z1", "Barrel_Temp_Z2", "Barrel_Temp_Z3", "Barrel_Temp_Z4",
            "Hopper_Temp",
            "Injection_Pressure_Real_Time", "Screw_Position",
            "Injection_Peak_Press", "Max_Injection_Rate", "Screw_Velocity",
            "VP_Time", "VP_Position", "Weighing_Start_Position", "VP_Press",
            "Plasticizing_Time", "Plasticizing_Start_Position", "Plasticizing_End_Position",
            "Plasticizing_RPM", "Minimum_Cushion",
            "Cooling_Time", "Back_Flow"
        }; // 원시데이터 총 26컬럼 중 No_Shot과 Decompression_Time, _ID를 제외한 23개 컬럼
        /*
        - No_Shot : Lot 구분에만 쓰는 순번. 값 자체는 설비 상태와 무관.
        - _ID : 단순 식별자. 행 번호와 같아서 학습에 넣으면 순서를 외우게 된다.
        - Decompression_Time : 가이드북 변수 목록에는 있으나, 아래 실측에서 분산이 0에 가까우면 제외
        
        */ 

        private const int MinShotsPerLot = 100; // shot가 100개 미만인 Lot은 비정상 운전(시운전, 중단 등)으로 보고 분석에서 제외(가이드북에서 제시한 기준)

        public List<LotSummary> LoadAndSummarize(string csvPath)// csv를 읽어 Lot단위로 요약한 목록을 출력하는 메서드
        {
            if(!File.Exists(csvPath))
            {
                throw new FileNotFoundException($"CSV 파일을 찾을 수 없습니다. : {csvPath}");
            }

            System.Console.WriteLine($"CSV 파일 읽는 중 : {Path.GetFileName(csvPath)}");

            var sw = Stopwatch.StartNew(); // 경과시간 측정 시작

            // 헤더를 읽어 컬럼 인덱스를 찾는다.
            using var reader = new StreamReader(csvPath); // StreamReader를 using으로 감싸서 자동으로 닫히도록 함 
            string? headerLine = reader.ReadLine() ?? throw new InvalidDataException("빈 파일입니다."); // ReadLine()메서드로 파일 읽기를 시작하고 csv 파일이 비어있으면 예외 발생

            var header = headerLine.Split(',').Select(h =>h.Trim()).ToArray(); // 헤더를 컴마로 스플릿하고 각 요소의 공백을 제거하여 배열로 저장
            int noShotIdx = Array.IndexOf(header, "No_Shot"); // No_Shot 컬럼의 인덱스를 찾는다.(IndexOf() : 배열에서 특정 값의 인덱스를 정수로 반환)
            if(noShotIdx < 0) // No_Shot 컬럼이 없으면 예외 발생
            {
                throw new InvalidDataException("No_Shot 컬럼이 없습니다.");
            }

            var featureIdx = new int[FeatureNames.Length];// 분석에 사용할 23개 컬럼의 인덱스를 저장할 배열

            for(int i=0; i<FeatureNames.Length; i++)
            {
                featureIdx[i] = Array.IndexOf(header, FeatureNames[i]);// FeatureNames에 있는 컬럼 이름을 header에서 찾아 인덱스를 저장

                if(featureIdx[i] < 0)// 찾지 못하면 예외 발생
                {
                    throw new InvalidDataException($"컬럼을 찾을 수 없습니다. : {FeatureNames[i]}");
                }
                // csv 내 컬럼 위치를 하드코딩하면 순서가 틀어졌을 떄 예외가 발생하지 않고 잘못된 데이터를 학습에 넣게 되므로, 컬럼 이름으로 인덱스를 찾도록 구현
            }

            // Lot 단위로 데이터를 끊어 읽는다.
            var lots = new List<LotSummary>(); // Lot 단위 요약을 담을 리스트
            var buffer = new List<float[]>(); // Lot 단위로 shot 데이터를 담을 임시 버퍼
            int lotIndex = 0; // Lot 번호를 0부터 시작하도록 초기화
            long lineNo = 1;  // csv 라인 번호
            int parseErrors = 0; 

            string? line; 

            while ((line = reader.ReadLine()) !=null)
            {
                lineNo++;
                if(line.Length == 0)
                    continue;
                
                var cols = line.Split(','); // csv 컬럼을 컴마로 스플릿

                if (cols.Length < header.Length) // csv 컬럼 수가 맞지 않다면 파싱 에러
                {
                    parseErrors++;
                    continue;
                }

                if(cols[noShotIdx].Trim() == "0" && buffer.Count > 0) // No_Shot 컬럼의 값이 0이면 새 Lot의 시작임.
                {
                    lots.Add(Summarize(lotIndex++, buffer)); // 해당 Lot정보를 저장
                    buffer.Clear();
                }

                var values = new float[FeatureNames.Length];
                
                bool ok = true;

                for(int i=0; i< featureIdx.Length; i++)
                {
                    if(!float.TryParse(cols[featureIdx[i]], NumberStyles.Float, CultureInfo.InvariantCulture, out values[i]))
                    {
                        ok= false;
                        break;
                    }//한국어 윈도우에서도 소수점은 '.'이지만, 일부 로케일은 ','를 사용할 수 있으므로, 명시하지 않으면 실행 환경에 따라 파싱 결과가 달라지 수 있음.
                }

                if(!ok)
                {
                    parseErrors++;
                    continue;
                }
                buffer.Add(values);
            }

            if(buffer.Count > 0)
            {
                lots.Add(Summarize(lotIndex, buffer));// 마지막 Lot 저장
            }

            sw.Stop();
            System.Console.WriteLine($" 읽기 완료 : {lineNo - 1:N0}행, {sw.Elapsed.TotalSeconds:F1}초");
            
            if(parseErrors > 0)
            {
                System.Console.WriteLine($" 경고 : 파싱실패{parseErrors}행 건너 뜀");
            }
            
            return lots;

        }


        public LotSummary Summarize(int index, List<float[]>shots)// Lot 하나 -> 대표값 4종(Mean, Median, Q1, Q3)으로 요약하는 메서드
        {
            int n = FeatureNames.Length;
            var summary = new LotSummary
            {
              LotIndex = index,
              ShotCount = shots.Count,
              Mean = new float[n], 
              Median = new float[n],
              Q1 = new float[n],
              Q3 = new float[n]  
            };

            var column = new float[shots.Count]; // 컬럼 하나를 담을 임시 배열

            for(int c = 0; c < n; c++)
            {
                for(int r = 0; r < shots.Count; r++)
                {
                    column[r] = shots[r][c]; // 컬럼 하나를 임시 배열에 담는다.
                }
                summary.Mean[c] = column.Average(); // 평균 저장

                Array.Sort(column); // 백분위수를 구하기 위해 정렬

                summary.Q1[c] = Percentile(column, 0.25); // 1분위수 저장
                summary.Median[c] = Percentile(column, 0.50); // 중앙값 저장
                summary.Q3[c] = Percentile(column, 0.75); // 3분위수 저장
            }
            return summary;
        }

        private float Percentile(float[] sorted, double p)// 선형보간 백분위수 메서드(넘파이의 percentile과 동일)
        {
            // 가이드북에서는 np.percentile(data, [25, 75])를 사용했는데, numpy의 기본은 linear interpolation이므로, C#에서도 동일하게 구현
           // 단순히 sorted[n/4]로 구하면 25% 위치의 값이 아니라, 25% 위치보다 작은 값 중 가장 큰 값이 나오므로 IQR 경계가 달라져서 abnormal로 판정되는 Lot가 바뀔 수 있음. 따라서 선형보간을 구현하여 numpy와 동일하게 계산하도록 함.
            if(sorted.Length == 1)
            {
                return sorted[0];
            }

            double pos = (sorted.Length -  1) * p; // 0~1 사이의 백분위수 p를 0~(N-1) 사이의 위치로 변환
            int lo = (int)Math.Floor(pos); // 위치의 정수부 (버림)
            int hi = (int)Math.Ceiling(pos);// 위치의 정수부 + 1 (올림)

            if(lo == hi)
            {
                return sorted[lo];
            }
            return (float)(sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)); // 위치의 정수부와 소수부를 이용하여 선형보간
        
        }

        public List<LotSummary> FilterByShotCount(List<LotSummary> lots) // shot < 100 인 lot를 제거하는 메서드
        {
            var kept = lots.Where(l => l.ShotCount >= MinShotsPerLot).ToList();
            System.Console.WriteLine($" shot < {MinShotsPerLot} 제거 : {lots.Count} -> {kept.Count}개" + $"({lots.Count - kept.Count}개 제외)");

            for(int i=0; i< kept.Count; i++)
            {
                kept[i].LotIndex = i; // 제거 후 인덱스를 다시 매긴다. 이후 라벨링에서 이 번호를 기준으로 삼는다.
                
            }
            return kept;
        }
        

    }
}