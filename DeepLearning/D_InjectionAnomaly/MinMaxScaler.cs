using System;
using System.Collections.Generic;
using System.Linq;

namespace FactoryLeadTimePrediction.DeepLearning.D_InjectionAnomaly
{
    public class MinMaxScaler // 데이터의 각 컬럼을 0~1로 정규화 하는 클래스. sklearn의 MinMaxScaler와 같은 동작을 수행한다.
    {
        private float[] _min = Array.Empty<float>();
        private float[] _max = Array.Empty<float>();

        public void Fit(List<float[]> data) // 학습 데이터에서 컬럼별 min/max를 구하는 함수
        {
            int n = data[0].Length;

            _min = new float[n];
            _max = new float[n];

            for(int c = 0; c < n; c++)
            {
                _min[c] = data.Min(row => row[c]);
                _max[c] = data.Max(row => row[c]);
            }
            /*
            Fit은 반드시 normal(학습데이터)에만 적용하애 함
            - abnormal까지 포함해서 min/max를 구하면, 평가 데이터의 정보가 정규화 과정을 통해 학습에 새어 들어가는 데이터 누출 발생이 가능하기 때문
            */
        }

        public float[] Transform(float[] row) // 데이터 한 행을 0~1로 변환하는 함수
        {
            var result = new float[row.Length];

            for(int c = 0; c < row.Length; c++)
            {
                float range = _max[c] - _min[c];
                result[c] = range < 1e-10f ? 0f : (row[c] - _min[c]) / range;
                /*
                range가 0일 때 0을 반환하는 이유
                - 모든 값이 같은 컬럼이면 0으로 나누게 됨. NaN이 생기고, NaN은 역전파를 타고 모든 가중치를 오염시킨다. 
                - 1단계에서 분산 0 변수가 없음을 확인했으므로 실제로 걸릴 일은 없지만 방어해둠. 

                abnormal 데이터는 0~1을 벗어날 수 있음
                - min/max를 normal에서만 구했으므로, 더 극단적인 abnormal 값은 음수나 1 초과가 될 것. 
                
                */ 
            }
            return result;
        }

        public List<float[]> Transform(List<float[]> data) => data.Select(Transform).ToList(); // 0~1로 변환된 데이터들을 리스트화
    }
}