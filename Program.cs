using System;
using System.Collections.Generic;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers.LightGbm;
using FactoryLeadTimePrediction.LightGBM.A_RealDataLeadTime;
using FactoryLeadTimePrediction.LightGBM.B_SyntheticLeadTime;
using FactoryLeadTimePrediction.DeepLearning.A_CastingDefectClassification;
using TorchSharp;
using static TorchSharp.torch;
using FactoryLeadTimePrediction.DeepLearning.B_TorchSharpGradCAM;
using FactoryLeadTimePrediction.DeepLearning.C_OnnxExport;
using FactoryLeadTimePrediction.DeepLearning.D_InjectionAnomaly;

namespace FactoryLeadTimePrediction
{

    class Program
    {
        static void Main(string[] args)
        {
            // ---------- 00_LeadTimeTest : 더미데이터 LightGBM 학습/예측/기여도 (완료) ----------
            // var lightGBMInstance01 = LightGBM_LeadTimeTest.Instance();
            // lightGBMInstance01.StartLightGBM_LeadTimeTest();

            // ---------- A_RealDataLeadTime : 실데이터 CSV 전처리 (1단계) ----------
            //var realDataInstance = LightGBM_RealDataLeadTime.Instance();
            //realDataInstance.StartRealDataLeadTime();

            
            // ---------- A_RealDataLeadTime : 학습 및 평가 (2단계) ----------
            //var realDataInstance = LightGBM_RealDataLeadTime.Instance();
            //realDataInstance.StartRealDataTraining();

            // ---------- B_SyntheticLeadTime : 파이프라인 검증 ----------
            //var syntheticInstance = LightGBM_SyntheticLeadTime.Instance();
            //syntheticInstance.StartSyntheticLeadTime();

            // ---------- DeepLearning A : 주조품 양/불량 분류
            //var castingInstance = DeepLearning_CastingDefect.Instance();
            //castingInstance.StartCastingDefectClassification();

            // ---------- DeepLearning A : 512x512 추가 검증 ----------
            //var castingInstance = DeepLearning_CastingDefect.Instance();
            //castingInstance.StartExternalValidation();

            // ---------- DeepLearning B : TorchSharp 단계 1 ----------
            //var tsInstance = TorchSharp_CastingDefect.Instance();
            // tsInstance.Step1_VerifyPipeline();   // 단계 1 : 파이프라인 검증 (완료)
             //tsInstance.Step2_Train();            // 단계 2 : 학습 및 평가 (완료, test 97.62% / FN 12건)
            //tsInstance.Step3_AnalyzeMisclassified(); // 단계 3 : 오분류 샘플 분석

            // ---------- DeepLearning C : ONNX 내보내기 ----------
            // var onnxInstance = OnnxExporter.Instance();
            // onnxInstance.Step1_TryExport();

            // ---------- DeepLearning D : 사출성형 이상탐지 (1단계) ----------
            var injectionInstance = InjectionAnomalyDetector.Instance();
            //injectionInstance.Step1_LoadAndSummarize(); // 1단계 : CSV 데이터 분석
           // injectionInstance.Step2_Label(); // 2단계 : IQR 라벨링
           injectionInstance.Step3_TrainAutoEncoder(); // 3단계 : 오토인코더
           injectionInstance.Diagnose_CompareSegments();   // 진단 : 구간 비교
           injectionInstance.Diagnose_BarrelTemp();   // 진단 : 배럴 온도
        }
    }
}