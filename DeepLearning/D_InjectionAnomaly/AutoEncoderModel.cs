using System;
using System.Linq;
using Tensorflow.Operations.Activation;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using TorchTensor = TorchSharp.torch.Tensor;

namespace FactoryLeadTimePrediction.DeepLearning.D_InjectionAnomaly
{
    public class AutoEncoderModel : Module<TorchTensor, TorchTensor> // 대칭 구조의 오토인코더 클래스.
    {

        /*
        입력 23 -> [Dropout 0.3] -> 22 -> 11(보틀넥) -> 22 -> 23
            왜 11이 병목인가?
                - 중간을 좁히지 않으면 모델이 항등함수를 학습하게 됨. 입력을 그대로 출력하면 복원오차가 0이지만, 이상데이터도 완벽히 복원해버려 탐지능력도 0이됨.
                - 23차원을 11차원으로 강제 압축하면, 모델은 정상 데이터에 공통된 패턴만 남길 수밖에 없음. 그 패턴에서 벗어난 입력은 복원이 잘 안될 것.
                - 즉, "복원 오차가 작다" != "이상을 잘 잡는다" 이며, 병목이 둘을 이어줄 수 있음.
                - 가이드북은 처음 15차원 -> 5차원 압축을 시도했다가, 22 -> 11로 바꾸어 정밀도를 93->98로 올림 

        Dropout : 모델이 입력 데이터를 단순히 암기하는 것(즉, 과적합)을 막고, 데이터의 핵심 특징과 패턴을 학습하도록 강제하는 정규화 기법.
            - 일반적인 오토인코더는 입력과 출력을 똑같이 만드는 것이 목표이므로, 은닉층(Latent Space)의 크기가 충분하면 특징을 압축하지 않고 입력값을 그대로 복사해 통과시키는 항등 함수(Identity Function)처럼 학습될 위험이 있음
            - 이때 드롭아웃을 적용하면 일부 정보가 강제로 누락되므로, 모델은 남은 정보만으로 원본을 복원하기 위해 데이터의 본질적인 구조를 파악하게 됨.
            - 적용 위치에 따른 역할과 차이
                1. 입력층(Input Layer)에 적용 시 : 입력 데이터 일부 손실(노이즈 주입) -> 디노이징 오토인코더(DAE)의 핵심 기법으로, 입력 픽셀이나 시계열 값 일부를 0으로 지운 뒤 원본을 복원하게 만든다,
                2. 인코더 은닉층에 적용 시 : 특징 추출 강건성 확보 -> 특정 뉴런에 의존하지 않고 다양한 뉴런이 고르게 특징을 추출하도록 유도
                3. 잠재 공간(Latent Space)에 적용 시 : 정보 병목 강화 -> 보통 차원 자체가 이미 작기 때문에, 드롭아웃을 적용하지 않거나 매우 낮게(0.1 이하) 설정
                4. 디코더 은닉층에 적용 시 : 복원 과적합 방지 -> 재구성 과정에서 특정 경로에만 의존하여 노이즈까지 복원하는 현상을 줄여줌
            - 입력층에 노이즈 목적으로 쓸 때는 0.1 ~ 0.3 정도를 주로 사용, 은닉층에는 일반적인 신경망과 비슷하게 0.2 ~ 0.5 사이를 사용
            - 잠재 공간(Bottleneck)에 너무 높은 비율을 주면 복원 성능이 급격히 떨어질 수 있음
             -이상 탐지 용도로 오토인코더를 사용할 때는 평가 모드(model.eval())로 전환하여 드롭아웃을 끄고 재구성 오차(Reconstruction Error)를 계산해야 일관된 임계값 기준을 세울 수 있음(단, 불확실성 추정을 위해 의도적으로 켜두는 MC Dropout 기법은 예외)
             - 센서나 시계열 데이터에 입력 드롭아웃을 적용하면 일시적인 센서 결측치나 노이즈가 발생해도 정상 패턴을 복원해 내는 강건한 모델을 만들 수 있습니다.
        */

        private readonly Dropout dropout; 
        private readonly Linear enc1, enc2, dec1, dec2; // 커스텀 모듈 클래스 사용 시 TorchSharp 강제 규칙 : 반드시 프로퍼티가 아닌 필드로 선언해야 리플렉션으로 탐색됨. 즉, get;setl으로 호출하면 안됨

        public AutoEncoderModel(int inputDim, double dropoutRate = 0.3) : base(nameof(AutoEncoderModel))
        {
            dropout = Dropout(dropoutRate); // 입력 직후에 드롭아웃을 두는 이유 : 학습 중 입력의 30%를 무작위로 0으로 만든다. 
                                            // 모델은 일부가 빠진 상태에서도 원본을 복원해야 하므로, 변수 간 관계를 더 튼튼하게 배울 수 있음. (DAE) -> 331행밖에 없으므로, 과적합 억제가 중요. 
                                            // eval() 모드에서는 자동으로 꺼짐

            //TorchSharp.nn의 Linear() : 입력 데이터에 선형변환을 적용하는 Fully Connected Layer 생성 함수. 파이토치의 torch.nn.Linear를 옮겨놓은 것.
            /*
                선형변환 y = x(W^T) + b  ==> 입력 텐서 x에 학습 가능한 가중치 행렬 W의 전치를 곱하고 편향(b)을 더한다. -> 입력 텐서의 마지막 차원(inputSize) 크기를 지정된 출력 차원(OutputSize) 크기로 변환(앞쪽의 배치(batch)나 시퀀스 차원은 그대로 유지) 
                활성함수 미포함 : 순수한 선형 연산만 수행하므로, 비선형성을 주려면 뒤에 ReLU(), Sigmoid()등을 별도로 연결해야 함

                Linear() 주요 파라미터
                - long inputSize : 입력 샘플의 마지막 차원(특성) 크기
                - long outputSize : 출력 샘플의 마지막 차원(특성) 크기
                - bool hasBias : 편향 파라미터를 추가하여 학습 여부 결정
                - dtype / device : 텐서의 데이터타입이나 연산장치 지정
            */
            enc1 = Linear(inputDim, 22); 
            enc2 = Linear(22, 11);
            dec1 = Linear(11, 22);
            dec2 = Linear(22, inputDim);

            RegisterComponents(); // TorchSharp의 RegisterComponents()란, 사용자 정의 모듈(Module 상속 클래스) 내부에 선언된 하위 레이어(Submodules)와 텐서 버퍼(Buffers)를 상위 모델에 자동으로 등록하는 초기화 메서드
            // PyTorch에서는 객체 속성에 레이어를 할당하면 동적으로 자동 추적되지만, 정적 타입 언어인 C#에서는 리플렉션(Reflection)을 통해 명시적으로 등록해 주어야 부모 모듈이 자식 레이어들을 인식할 수 있음
            // 커스텀 모듈 클래스 사용 시 TorchSharp 강제 규칙 : 모든 하위 모듈과 텐서 필드에 인스턴스를 할당한 다음에 RegisterComponents()를 호출해야 하며, 가중치 로드(this.load(...))나 GPU 이동(this.to(CUDA))은 반드시 RegisterComponents() 이후에 실행해야 함
            
            /*
            ResiterComponents()를 호출하지 않으면, 아래 기능들이 정상 작동하지 않음
            - 학습 파라미터 추적(parameters().옵티마이저(아담, SGD 등))에 model.parameters를 넘길때, 등록되지 않은 하위 레이어의 가중치는 누락되어 학습이 전혀 이루어지지 않음
            - 장치 이동(to(device)).model.to(CUDA) 를 호출해도 등록된 하위 모듈들만 GPU로 이동하며, 미등록 레이어는 CPU에 남아서 장치 불일치 런타임 에러 유발
            - 모드 전환(train() / eval()) : Dropout이나 BatchNorm같은 레이어의 학습/추론 모드 전환이 전파되지 않음
            - 모델 저장 및 불러오기 불가(save() / load()) -> TorchSharp 공식 문서에 따르면, 필드 이름을 Key로 삼아 가중치를 매핑하기 때문에, 등록이 누락되면 가중치가 저장되거나 복원되지 않음
            */
        }

        public override TorchTensor forward(TorchTensor input)
        {
            var x = dropout.forward(input); // 입력 23차원

            x = functional.relu(enc1.forward(x));  // 22차원
            x = functional.relu(enc2.forward(x)); // 병목 11차원
            x = functional.relu(dec1.forward(x)); // 22차원
            x = functional.relu(dec2.forward(x)); // 출력 23차원

            /*
            출력층에도 ReLU를 쓰는 이유
            - 일반적인 오토인코더는 출력층에 활성화를 안 두거나 sigmoid를 사용하는데, 여기서 ReLU를 쓰는 것은 입력이 MinMax 정규화를 거쳐 0~1범위이기 때문
            - 음수가 나올 수 없으므로 ReLU가 해롭지 않음.
            - 다만 ReLU는 1을 넘는 값도 그대로 통과시킴. 시그모이드였다면 0~1로 눌렸을 것. 가이드북 설정에는 렐루를 썼는데, 성능이 안나오면 여기를 바꾸어 본다.
            */
            
            return x;
        }

        public long CountTrainableParameters() => parameters().Where(p => p.requires_grad).Sum(p => p.numel()); // 기대값 계산
        /*
        기대값 계산
            enc1 : 23*22 + 22 =  528
            enc2 : 22*11 + 11 =  253
            dec1 : 11*22 + 22 =  264
            dec2 : 22*23 + 23 =  529
            합계              = 1,574
        이 숫자가 다르면 RegisterComponents나 층 크기가 잘못된 것이다.
        */

    }
}