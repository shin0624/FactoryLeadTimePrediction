using System;
using System.IO;
using System.Linq;
using System.Reflection;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using Onnxify;
using Onnxify.TorchSharp;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

using TorchTensor = TorchSharp.torch.Tensor;
using OrtTensors = Microsoft.ML.OnnxRuntime.Tensors;
using OrtValue = Microsoft.ML.OnnxRuntime.NamedOnnxValue;
using FactoryLeadTimePrediction.DeepLearning.B_TorchSharpGradCAM;


namespace FactoryLeadTimePrediction.DeepLearning.C_OnnxExport
{
    public class OnnxExporter// TorchSharp 모델을 ONNX로 내보내는 클래스. Onnxify 패키지를 사용하여 c#환경에서 onnx모델을 다룰 수 있다.
    {
        /*
        기존 c# 환경에서는 onnx모델을 실행할 때 입출력 텐서 이름과 차원을 문자열/배열로 직접 맞추어야 해서 번거로웠으나, Onnxify는 이러한 과정을 자동화하여 C# 생태계 간 연동성을 유연하게 해준다.
        - Onnxify.ModelGenerator : 프로젝트에 포함된 .onnx 모델 파일을 분석해, 컴파일 시점에 타입이 지정된(Strongly-typed) C# 래퍼 코드를 자동으로 생성하는 소스 생성기. 이를 통해 문자열 오타 등으로 인한 런타임 오류 방지 가능
        - Onnxify.TorchSharp : C#용 PyTorch 라이브러리인 TorchSharp로 작성한 모델을 파이썬으로 전환하지 않고 C# 내에서 직접 ONNX 그래프로 내보내고 수정할 수 있게 연결해 주는 브리지
        - Onnxify.CLI : 터미널에서 .onnx 또는 .safetentors 파일 구조를 검사하고, 기존  onnx 모델을 바탕으로 c# 프로젝트 코드를 생성해주는 도구
        - 사용 시 장점 : 파이썬 의존성 제거, 모델 입출력 형식이 C# 클래스와 메서드로 자동 생성되므로, 인텔리센스를 사용해서 안전하게 추론코드 작성 가능
        */
        private static OnnxExporter? _instance;
        public static OnnxExporter Instance() => _instance ??= new OnnxExporter();

        private const string ModelPath = "models/TorchSharp_CastingDefect.dat";// 딥러닝 모델 경로
        private const string PretrainedPath = "models/MobileNet_V2_Weights.IMAGENET1K_V2"; //MobileNetV2 사전학습 가중치 경로
        private const string OnnxOutputPath = "models/CastingDefect.onnx";// onnx 모델 내보내기 경로
        private const int ImageSize = 300; // 학습할 때 300으로 학습했기 때문에, 설정 통일
        private const int Opset  = 17; // Opset : 딥러닝 모델을 ONNX포맷으로 변환할 때 사용하는 연산자 버전 번호.모델을 PyTorch나 TensorFlow에서 ONNX로 내보낼 때(opset_version), 어떤 버전의 ONNX 표준 연산자 세트를 기준으로 그래프를 구성할지 지정하는 역할을 함.
        //  Unity Sentis가 지원하는 오프셋 범위가 7~25
        /*
        OPSET이 필요한 이유
        - 딥러닝 프레임워크와 추론 엔진(TensorRT, OpenVINO, ONNX Runtime 등)은 계속 업데이트되며 새로운 연산자나 개선된 기능이 추가됨.
        - 호환성 유지 : 구버전 추론 엔진을 쓰는 환경(구형 엣지 디바이스, 구버전 TensorRT)에서는 최신 ONNX 연산자를 인식하지 못해 에러가 발생. 이때 opset 버전을 낮춰서 변환해야 정상 작동.
        - 최신 기능 지원 : 반대로 최신 MobileNetV3의 Hardswish 같은 특정 활성화 함수나 최적화 연산을 효율적으로 표현하려면 일정 버전 이상의 opset이 필요.
        */
        private const int IrVersion = 8; //ONNX 런타임1.20은 최대 10


        public void Step1_TryExport() // onnx 변환이 되는지 확인. 안되면 어느 연산자가 막히는지 확인하는 메서드.
        {
            System.Console.WriteLine("==========[ONNX 변환] 검증 ==========");
            
            // 학습된 모델 로딩
            if(!File.Exists(ModelPath))
            {
                System.Console.WriteLine($"[중단] {ModelPath} 가 없습니다. Step2_Train()을 먼저 실행하세요.");
                return;
            }

            var model = new MobileNetV2Classifier(PretrainedPath, numClasses : 2);
            model.load(ModelPath);
            model.eval(); 
            /*
            model.eval() 호출이 필수인 이유
            - DropOut이 켜진 상태로 export하면 ONNX 그래프에 DropOut 노드가 들어감. 추론 전용 모델에 DropOut은 불필요하고, Sentis가 처리해야 할 노드만늘어나게 됨.
            - BatchNorm도 train모드이면 배치 통계를 쓰는 형태로 export되어 결과가 달라지게 된다.
            */
            System.Console.WriteLine($"모델 로딩 완료 : {ModelPath}");
            System.Console.WriteLine($" 파라미터 : {model.parameters().Sum(p => p.numel()):N0개}");

            //더미 입력
            var dummyInput = torch.randn(1, 3, ImageSize, ImageSize); 
            /*
            더미 입력이 필요한 이유
            - onnx는 그래프를 저장하는 형태임. 그래프는 실제 텐서를 한 번 흘려봐야 확정된다.
            - 입력 shape가 그래프에 고정되므로, 여기 넣은 크기가 유니티에서 쓸 입력 크기가 된다.
            - ImageSize를 학습할 때와 다르게 넣으면 Unity 추론 결과가 조용히 틀리게 됨.
            */

            //변환 시도
            System.Console.WriteLine();
            System.Console.WriteLine($"ONNX 변환 시도 (opset {Opset}, 입력 [1, 3, {ImageSize}, {ImageSize}])...");

            try
            {
                // ---------- 모델과 그래프 생성 ----------
                var onnxModel = OnnxModel.Create(new OnnxModelCreationOptions
                {
                    Opset = 17,
                    IrVersion = 8,
                    ProducerName = "FactoryLeadTimePrediction"
                });
                /*
                Opset 17 / IrVersion 8 로 낮춘 이유
                    - Onnxify 기본 IrVersion은 11인데, ONNX Runtime 1.20은 최대 10까지만 지원한다.
                      ("Unsupported model IR version: 11, max supported IR version: 10")
                    - Unity Sentis 2.6은 opset 7~25를 지원한다고 문서화되어 있지만,
                      IR 버전은 명시가 없다. 보수적으로 8을 쓰면 양쪽 모두 안전하다.
                    - MobileNetV2가 쓰는 연산자(Conv, BatchNorm, Clip, Add, GlobalAveragePool, Gemm)는
                      전부 오래된 opset에도 있으므로 17로 낮춰도 손해가 없다.
                */

                var g = onnxModel.Graph;
                IOnnxGraphEdge cur = g.AddInput("image",
                    OnnxTensorType.Create<float>(new OnnxDimension[] { 1L, 3L, ImageSize, ImageSize }, "IMAGE"));

                // ---------- features 19개 블록 ----------
                var features = (Sequential)((torch.nn.Module)model.Features);
                foreach (var child in ((torch.nn.Module)features).named_children())
                {
                    cur = child.module.GetType().Name == "InvertedResidual"
                        ? ExportInvertedResidual(child.module, g, cur)
                        : ((Module<TorchTensor, TorchTensor>)child.module).Export(g, cur);
                }
                /*
                왜 블록을 하나씩 도는가  ★이번 변환의 핵심
                    - features 자체는 Sequential이므로 features.Export(g, input) 한 줄이면 될 것 같지만,
                      그 안에 InvertedResidual(torchvision 고유 클래스)이 들어 있어
                      NotImplementedException: Not implemented for 'MobileNetV2+InvertedResidual' 이 난다.
                    - Onnxify는 Conv2d/BatchNorm2d/ReLU6/Sequential은 알지만 torchvision 고유 타입은 모른다.
                    - 그래서 InvertedResidual만 직접 풀어주고 나머지는 Onnxify에 맡긴다.
                */

                // ---------- 분류층 ----------
                cur = g.GlobalAveragePool(g.NextName("gap"), new GlobalAveragePoolInputOptions { X = cur });
                cur = g.Flatten(g.NextName("flat"), new FlattenInputOptions { Input = cur, Axis = 1 });
                cur = ((Sequential)GetClassifier(model)).Export(g, cur);
                // forward()의 adaptive_avg_pool2d -> flatten(1) -> classifier 경로를 그래프로 옮긴 것이다.

                // ---------- 출력 연결 ----------
                var outVal = g.AddOutput("logits",
                    OnnxTensorType.Create<float>(new OnnxDimension[] { 1L, 2L }, ""));
                g.Identity("out_id", new IdentityInputOutputOptions { Input = cur, Output = outVal });
                /*
                Identity 노드를 쓰는 이유
                    - g.AddOutput((OnnxValue)cur) 로 직접 캐스팅하면
                      InvalidCastException: OnnxEdge -> OnnxValue 가 난다.
                    - 그래프의 '출력 값(OnnxValue)'과 '노드 간 연결(OnnxEdge)'은 다른 개념이다.
                    - Identity는 입력을 그대로 통과시키는 연산자이므로, 둘을 잇는 데 쓴다.
                      추론 성능에 영향이 없고 ONNX에서 흔히 쓰이는 관용이다.

                출력이 로짓인 점에 주의
                    - softmax를 그래프에 넣지 않았다. Unity 쪽에서 직접 적용해야 한다.
                    - 학습 때 CrossEntropyLoss가 내부에서 softmax를 했으므로 모델은 로짓을 낸다.
                */

                onnxModel.Save(OnnxOutputPath, overwrite: true);

                Console.WriteLine($"✅ 변환 성공 : {OnnxOutputPath}");
                Console.WriteLine($"   파일 크기 : {new FileInfo(OnnxOutputPath).Length / 1024.0 / 1024.0:F1} MB");
            }
            catch (NotImplementedException ex)
            {
                Console.WriteLine($"❌ 미지원 모듈 : {ex.Message}");
                Console.WriteLine("   -> Onnxify가 이 타입을 모른다. InvertedResidual처럼 직접 풀어줘야 한다.");
                return;
            }
            catch (Exception ex)
            {
                Console.WriteLine($"❌ 변환 실패 : {ex.GetType().Name}");
                Console.WriteLine($"   {ex.Message}");
                return;
            }

            // 수치 검증
            VerifyAgainstOriginal(model, dummyInput);
        }

        private void VerifyAgainstOriginal(MobileNetV2Classifier model, TorchTensor dummyInput)// TorchSharp 모델 원본과 ONNX 출력이 같은지 확인하는 메서드.
        {
            Console.WriteLine();
            Console.WriteLine("---------- 수치 검증 (원본 vs ONNX) ----------");
            /*
            왜 반드시 검증해야 하는가?
                - 변환이 성공해도 그래프가 올바르다는 보장은 없다. 레이어 하나가 잘못 매핑되어도 예외 없이 .onnx 파일이 나온다.
                - 그 상태로 Unity에 넣으면 "Unity에서만 결과가 이상하다"가 되고, 원인이 변환인지 전처리인지 Sentis인지 구분할 수 없게 된다.
                - 이 프로젝트에서 R채널 버그를 몇 주간 못 찾은 것과 같은 유형의 위험이다.
                - 여기서 수치가 일치하면, 이후 Unity에서 결과가 다를 때 원인을 전처리 하나로 좁힐 수 있다.
            */

            //원본 TorchSharp 모델 추론
            float[] originalOutput;
            using (torch.no_grad())
            {
                var logits = model.forward(dummyInput);
                var probs = torch.nn.functional.softmax(logits, dim : 1);
                originalOutput = probs.reshape(2).data<float>().ToArray();
            }

            System.Console.WriteLine($"  TorchSharp : defect={originalOutput[0]:F6}  ok={originalOutput[1]:F6}");

            // ONNX 런타임 추론
            try
            {
                using var session = new InferenceSession(OnnxOutputPath);// Microsoft.ML.OnnxRuntime 내 메서드

                var inputArray = dummyInput.reshape(1 * 3 * ImageSize * ImageSize).data<float>().ToArray();
                var tensor = new OrtTensors.DenseTensor<float>(
                    inputArray, new[] { 1, 3, ImageSize, ImageSize });

                string inputName = session.InputMetadata.Keys.First();
                Console.WriteLine($"  ONNX 입력 이름 : \"{inputName}\"  (Unity에서 이 이름을 써야 한다)");

                var inputs = new[] { OrtValue.CreateFromTensor(inputName, tensor) };

                using var results = session.Run(inputs);
                var onnxLogits = results.First().AsEnumerable<float>().ToArray();

                //softmax 적용 (ONNX 그래프에 softmax가 없다면 여기서 해야 함)
                float max = onnxLogits.Max();
                var exp = onnxLogits.Select(v => MathF.Exp(v - max)).ToArray();

                float sum = exp.Sum();
                var onnxProbs = exp.Select(v => v / sum).ToArray();

                 Console.WriteLine($"  ONNX       : defect={onnxProbs[0]:F6}  ok={onnxProbs[1]:F6}");

                 float diff = Math.Max(
                    Math.Abs(originalOutput[0] - onnxProbs[0]),
                    Math.Abs(originalOutput[1] - onnxProbs[1])
                 );

                 Console.WriteLine($"  최대 차이  : {diff:E3}");
                Console.WriteLine();

                if (diff < 1e-4f)
                {
                    Console.WriteLine("     일치. 변환이 올바르다.");
                    Console.WriteLine("     * float32 연산 순서 차이로 1e-5 수준의 오차는 정상이다.");
                }
                else
                {
                    Console.WriteLine("     차이가 크다. 그래프 매핑에 문제가 있을 수 있다.");
                    Console.WriteLine("     Unity에 넣기 전에 원인을 찾아야 한다.");
                }

                // Unity 연동에 필요한 정보 출력
                Console.WriteLine();
                Console.WriteLine("---------- Unity 연동 정보 ----------");
                Console.WriteLine($"  입력 이름  : {inputName}");
                Console.WriteLine($"  입력 shape : [1, 3, {ImageSize}, {ImageSize}]  (NCHW)");
                Console.WriteLine($"  출력 이름  : {session.OutputMetadata.Keys.First()}");
                Console.WriteLine($"  출력 shape : [1, 2]  (0=defect, 1=ok)");
                Console.WriteLine($"  정규화     : ImageNet mean(0.485,0.456,0.406) std(0.229,0.224,0.225)");
                Console.WriteLine($"  * 이 값들을 Unity 스크립트에 그대로 옮겨야 한다.");
            }
            catch(Exception ex)
            {
                Console.WriteLine($"  ONNX Runtime 검증 실패 : {ex.Message}");
            }
        }

        private IOnnxGraphEdge ExportInvertedResidual(torch.nn.Module ir, OnnxGraph g, IOnnxGraphEdge input) // torchvision의 InvertResidual을 ONNX 노드로 직접 변환하는 메서드
        {
            bool useRes = (bool)ir.GetType().GetField("use_res_connect", BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance)!.GetValue(ir);
            /*
                리플렉션으로 use_res_connect를 읽는 이유
                - InvertedResidual은 TorchSharp 내부 클래스(MobileNetV2+InvertedResidual)라 public API로 노출되지 않는다.
                - 이 플래그는 stride==1 && in_channels==out_channels 일 때 true이며, 그때만 residual 연결(x + conv(x))이 적용된다.
                - 19개 블록 중 일부만 true다. 전부 더하거나 전부 빼면 결과가 완전히 달라진다.
            */

            var conv = (Sequential)ir.named_children().First(c => c.name == "conv").module;
            var convOut = conv.Export(g, input);
            // conv는 Sequential이고, 그 내부는 Conv2d/BatchNorm2d/ReLU6뿐이라 Onnxify가 처리할 수 있다.

            if (!useRes) return convOut;

            return g.Add(g.NextName("res_add"), new AddInputOptions { A = input, B = convOut });
            // residual 연결 = ONNX의 Add 노드 하나. Sentis도 Add를 지원한다.
            
        }

        private torch.nn.Module GetClassifier(MobileNetV2Classifier model)
        // private 필드 classifier를 꺼낸다.
        {
            return (torch.nn.Module)model.GetType()
                .GetField("classifier", BindingFlags.NonPublic | BindingFlags.Instance)!
                .GetValue(model)!;
            /*
            MobileNetV2Classifier에 공개 프로퍼티를 추가하는 편이 깔끔하다.
                public Sequential Classifier => classifier;
            그렇게 하면 이 리플렉션이 불필요해진다. 모델 쪽을 고칠 수 있다면 그쪽이 낫다.
            */
        }
    }
}