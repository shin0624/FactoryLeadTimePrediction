using System;
using System.Collections.Generic;

namespace FactoryLeadTimePrediction.DeepLearning.D_InjectionAnomaly
{
    public class ShotRecord // 원본 csv 한 행은 사출 1회(shot)를 의미
    {
        public int NoShot; // Lot 내 shot 순번. 0부터 증가하다가 다시 0이 되는 지점이 새 Lot의 시작임
        public float[] values = Array.Empty<float>(); // 분석에 사용될 공정변수 23개
        // 원시데이터에는 모든 공정변수가 float형태로 저장되어 있고, 이후 처리과정에서 평균, 중앙값, IQR이 전체 컬럼을 동일하게 순회하는 형태라서 배열로 쉽게 다룬다.
    }

    public class LotSummary// Lot 하나를 대표값으로 요약한 클래스. 오토인코더의 입력 1행에 해당
    {
        public int LotIndex; // 0부터 시작하는 Lot번호
        public int ShotCount; // 이 Lot에 포함된 shot 수(100 미만이면 제외 대상)
        public float[] Mean = Array.Empty<float>(); // Lot 내 shot들의 평균값
        public float[] Median = Array.Empty<float>(); // Lot 내 shot들의 중앙값
        public float[] Q1 = Array.Empty<float>(); // Lot 내 shot들의 1분위수
        public float[] Q3 = Array.Empty<float>(); // Lot 내 shot들의 3분위수

        public bool IsAbnormal; // Lot이 이상치인지 여부. true이면 이상치, false이면 정상치 -> IQR 라벨링에서 채우는 값으로, 학습에는 쓰지 않고 평가에만 사용
        
        // 최댓값, 최소값은 shot 하나가 튀면 LoT 전체를 이상치로 판단할 수 있으므로 제외
        // 평균은 이상치에 민감하고, 중앙값은 이상치에 둔감하므로, 평균과 중앙값을 모두 사용하여 이상치를 판단하는 것이 좋다.
        // Q1, Q3은 값 분포 범위 확인에 유용하므로 , 평균이 같아도 값 분포가 다르면 설비상태가 다르다고 판단 가능.
        // 라벨링 단계에서 4종 각각으로 iqr 이상치를 찾고 그 합집합을 abnornal로 판단

        public bool AbnormalByMean;   // 평균   기준 단독 판정
        public bool AbnormalByMedian; // 중앙값 기준 단독 판정
        public bool AbnormalByQ1;     // Q1     기준 단독 판정
        public bool AbnormalByQ3;     // Q3     기준 단독 판정
        /*
        합집합(IsAbnormal)만 남기면 "이 Lot이 왜 abnormal인가"를 되물을 수 없다.
        지금 FN 7개의 출처를 확인하려는 목적이 정확히 그것이다.
        학습에는 쓰지 않는다.
        */

    }
}