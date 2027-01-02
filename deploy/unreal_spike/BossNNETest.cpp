// Throwaway spike: do our ONNX graphs (float obs + bool mask) give the same actions in Unreal NNE as in Python?
#include "CoreMinimal.h"
#include "Misc/AutomationTest.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "NNE.h"
#include "NNEModelData.h"
#include "NNERuntimeCPU.h"
#include "UObject/StrongObjectPtr.h"

#if WITH_DEV_AUTOMATION_TESTS

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FBossNNETest, "BossSpike.NNE",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FBossNNETest::RunTest(const FString& Parameters)
{
	using namespace UE::NNE;
	const FString OnnxDir = TEXT("D:/Documents/RL_game_boss/deploy/onnx/");
	const FString CasePath = FPaths::ProjectSavedDir() / TEXT("nne_cases.bin");
	const TCHAR* Names[2] = { TEXT("boss_policy.onnx"), TEXT("player_policy.onnx") };

	TWeakInterfacePtr<INNERuntimeCPU> Runtime = GetRuntime<INNERuntimeCPU>(TEXT("NNERuntimeORTCpu"));
	if (!Runtime.IsValid()) { AddError(TEXT("NNERuntimeORTCpu not available")); return false; }

	TSharedPtr<IModelInstanceCPU> Instances[2];
	TStrongObjectPtr<UNNEModelData> Datas[2];
	for (int32 K = 0; K < 2; ++K)
	{
		TArray<uint8> Bytes;
		if (!FFileHelper::LoadFileToArray(Bytes, *(OnnxDir + Names[K]))) { AddError(TEXT("cannot read onnx")); return false; }
		Datas[K] = TStrongObjectPtr<UNNEModelData>(NewObject<UNNEModelData>());
		Datas[K]->Init(TEXT("onnx"), Bytes);
		TSharedPtr<IModelCPU> Model = Runtime->CreateModelCPU(Datas[K].Get());
		if (!Model.IsValid()) { AddError(FString::Printf(TEXT("CreateModelCPU failed: %s"), Names[K])); return false; }
		Instances[K] = Model->CreateModelInstanceCPU();
		if (!Instances[K].IsValid()) { AddError(TEXT("CreateModelInstanceCPU failed")); return false; }

		const uint32 ObsN = K == 0 ? 164u : 57u;
		const uint32 MaskN = K == 0 ? 39u : 12u;
		TArray<FTensorShape> Shapes;
		Shapes.Add(FTensorShape::Make({ 1u, ObsN }));
		Shapes.Add(FTensorShape::Make({ 1u, MaskN }));
		// status enums: 0 == Ok
		if (static_cast<int32>(Instances[K]->SetInputTensorShapes(Shapes)) != 0) { AddError(TEXT("SetInputTensorShapes failed")); return false; }
	}

	TArray<uint8> Raw;
	if (!FFileHelper::LoadFileToArray(Raw, *CasePath)) { AddError(TEXT("cannot read nne_cases.bin")); return false; }
	int64 Pos = 0;
	auto Read = [&Raw, &Pos](void* Dst, int64 Size)
	{
		check(Pos + Size <= Raw.Num());
		FMemory::Memcpy(Dst, Raw.GetData() + Pos, Size);
		Pos += Size;
	};

	int32 Count = 0, Mismatched = 0, Failed = 0;
	Read(&Count, 4);
	for (int32 C = 0; C < Count; ++C)
	{
		int32 Kind = 0, ObsN = 0, MaskN = 0, Expected = 0;
		Read(&Kind, 4); Read(&ObsN, 4); Read(&MaskN, 4);
		TArray<float> Obs; Obs.SetNumUninitialized(ObsN);
		TArray<uint8> Mask; Mask.SetNumUninitialized(MaskN); // one byte per bool
		Read(Obs.GetData(), ObsN * sizeof(float));
		Read(Mask.GetData(), MaskN);
		Read(&Expected, 4);

		TArray<float> Logits; Logits.SetNumZeroed(MaskN);
		int64 Action = -1;
		TArray<FTensorBindingCPU> In, Out;
		In.Add({ Obs.GetData(), static_cast<uint64>(ObsN) * sizeof(float) });
		In.Add({ Mask.GetData(), static_cast<uint64>(MaskN) });
		Out.Add({ Logits.GetData(), static_cast<uint64>(MaskN) * sizeof(float) });
		Out.Add({ &Action, sizeof(Action) });

		if (static_cast<int32>(Instances[Kind]->RunSync(In, Out)) != 0) { ++Failed; continue; }
		if (Action != Expected) { ++Mismatched; }
	}

	UE_LOG(LogTemp, Display, TEXT("BossSpikeNNE total=%d mismatched=%d failed=%d"), Count, Mismatched, Failed);
	TestTrue(TEXT("all actions match"), Count > 0 && Mismatched == 0 && Failed == 0);
	return true;
}

#endif
