// RUN: arm64-mlir-opt %s -split-input-file -triton-arm64-elementwise-fusion="vector-ext=sme" -triton-arm64-matmul-to-mmt4d="vector-ext=sme" | FileCheck %s --check-prefix=MMT4D
// RUN: arm64-mlir-opt %s -split-input-file --vector-ext=sme -optimize-triton-shared | FileCheck %s --check-prefix=SME
// RUN: arm64-mlir-opt %s -split-input-file --vector-ext=sve -optimize-triton-shared | FileCheck %s --check-prefix=SVE

// An fp16 matmul with an f32 accumulator: two k steps per widening FMOPA, one
// for each of the four ZA tiles, and no f32 FMOPA for an even k. The two rows
// are interleaved whole, once per input.

// SME-LABEL: func.func private @matmul_f16_sme_{{[0-9]}}(
// SME-NOT:     "arm_sme.intr.mopa"
// SME-COUNT-2: vector.interleave {{.+}} : vector<[8]xf16> -> vector<[16]xf16>
// SME-NOT:     vector.interleave
// SME:         "arm_sme.intr.mopa.wide"({{.+}}) <{tile_id = 0 : i32}> : (vector<[8]xi1>, vector<[8]xi1>, vector<[8]xf16>, vector<[8]xf16>) -> ()
// SME:         "arm_sme.intr.mopa.wide"({{.+}}) <{tile_id = 1 : i32}>
// SME:         "arm_sme.intr.mopa.wide"({{.+}}) <{tile_id = 2 : i32}>
// SME:         "arm_sme.intr.mopa.wide"({{.+}}) <{tile_id = 3 : i32}>
// SME-NOT:     "arm_sme.intr.mopa"

// The pack of A goes through one f16 ZA tile, 32 rows of 16 at SVL 512.

// SME-LABEL: func.func private @matmul_f16_sme_0(
// SME-NOT:     memref.load
// SME:         "arm_sme.intr.write.vert"({{.+}}) <{tile_id = 0 : i32}> : (i32, vector<[8]xi1>, vector<[8]xf16>) -> ()
// SME:         "arm_sme.intr.st1h.horiz"({{.+}}) <{tile_id = 0 : i32}>
// SVE-LABEL: func.func @matmul_f16(
// SVE-NOT:     arm_sme
func.func @matmul_f16(%a: memref<32x16xf16>, %b: memref<16x64xf16>, %c: memref<32x64xf32>) {
  %at = bufferization.to_tensor %a restrict : memref<32x16xf16> to tensor<32x16xf16>
  %bt = bufferization.to_tensor %b restrict : memref<16x64xf16> to tensor<16x64xf16>
  %ct = bufferization.to_tensor %c restrict writable : memref<32x64xf32> to tensor<32x64xf32>
  %m = linalg.matmul ins(%at, %bt : tensor<32x16xf16>, tensor<16x64xf16>) outs(%ct : tensor<32x64xf32>) -> tensor<32x64xf32>
  bufferization.materialize_in_destination %m in writable %c : (tensor<32x64xf32>, memref<32x64xf32>) -> ()
  return
}

// -----

// An odd k leaves one step, a widened f32 outer product. The f16 accumulator
// is computed in f32: an f16 ZA tile would need FEAT_SME_F16F16.

// MMT4D-LABEL: func.func @matmul_f16_acc_odd_k(
// MMT4D:         linalg.mmt4d {{.*}}ins({{.+}} : tensor<1x17x32x1xf16>, tensor<2x17x32x1xf16>) outs({{.+}} : tensor<1x2x32x32xf32>)
// MMT4D:         arith.truncf {{.+}} : f32 to f16
// SME-LABEL: func.func private @matmul_f16_acc_odd_k_sme_{{[0-9]}}(
// SME-NOT:     vector<[8]x[8]xf16>
// SME:         "arm_sme.intr.mopa.wide"
// SME:         "arm_sme.intr.mopa"({{.+}} : (vector<[4]xi1>, vector<[4]xi1>, vector<[4]xf32>, vector<[4]xf32>) -> ()
// SVE-LABEL: func.func @matmul_f16_acc_odd_k(
// SVE-NOT:     arm_sme
func.func @matmul_f16_acc_odd_k(%a: memref<32x17xf16>, %b: memref<17x64xf16>, %c: memref<32x64xf16>) {
  %at = bufferization.to_tensor %a restrict : memref<32x17xf16> to tensor<32x17xf16>
  %bt = bufferization.to_tensor %b restrict : memref<17x64xf16> to tensor<17x64xf16>
  %ct = bufferization.to_tensor %c restrict writable : memref<32x64xf16> to tensor<32x64xf16>
  %m = linalg.matmul ins(%at, %bt : tensor<32x17xf16>, tensor<17x64xf16>) outs(%ct : tensor<32x64xf16>) -> tensor<32x64xf16>
  bufferization.materialize_in_destination %m in writable %c : (tensor<32x64xf16>, memref<32x64xf16>) -> ()
  return
}

// -----

// The way torch-mlir writes a layer of an fp16 model: the input comes from a
// 3-D tensor and both inputs are extended to f32. The reshape is not folded
// into the matmul, and the mmt4d gets the f16 values.

// MMT4D-LABEL: func.func @torch_fp16_linear(
// MMT4D-NOT:     arith.extf
// MMT4D:         linalg.mmt4d {{.*}}ins({{.+}} : tensor<1x64x32x1xf16>, tensor<2x64x32x1xf16>) outs({{.+}} : tensor<1x2x32x32xf32>)
#id2 = affine_map<(d0, d1) -> (d0, d1)>
func.func @torch_fp16_linear(%x: tensor<1x32x64xf16>, %w: tensor<64x64xf16>) -> tensor<32x64xf32> {
  %zero = arith.constant 0.0 : f32
  %x2 = tensor.collapse_shape %x [[0, 1], [2]] : tensor<1x32x64xf16> into tensor<32x64xf16>
  %e0 = tensor.empty() : tensor<32x64xf32>
  %xe = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
    ins(%x2 : tensor<32x64xf16>) outs(%e0 : tensor<32x64xf32>) {
  ^bb0(%in: f16, %out: f32):
    %e = arith.extf %in : f16 to f32
    linalg.yield %e : f32
  } -> tensor<32x64xf32>
  %e1 = tensor.empty() : tensor<64x64xf32>
  %we = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
    ins(%w : tensor<64x64xf16>) outs(%e1 : tensor<64x64xf32>) {
  ^bb0(%in: f16, %out: f32):
    %e = arith.extf %in : f16 to f32
    linalg.yield %e : f32
  } -> tensor<64x64xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e0 : tensor<32x64xf32>) -> tensor<32x64xf32>
  %m = linalg.matmul ins(%xe, %we : tensor<32x64xf32>, tensor<64x64xf32>) outs(%init : tensor<32x64xf32>) -> tensor<32x64xf32>
  return %m : tensor<32x64xf32>
}

// -----

// Attention: one matmul per head.

// MMT4D-LABEL: func.func @attention(
// MMT4D:         %[[C12:.+]] = arith.constant 12 : index
// MMT4D:         scf.for {{.+}} to %[[C12]]
// MMT4D:           linalg.mmt4d
// MMT4D-NOT:     batch_m
// SME-LABEL: func.func private @attention_sme_{{[0-9]}}(
// SME:         "arm_sme.intr.mopa"
// SVE-LABEL: func.func @attention(
// SVE-NOT:     arm_sme
func.func @attention(%q: tensor<12x7x64xf32>, %k: tensor<12x64x7xf32>) -> tensor<12x7x7xf32> {
  %zero = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<12x7x7xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e : tensor<12x7x7xf32>) -> tensor<12x7x7xf32>
  %m = linalg.batch_matmul ins(%q, %k : tensor<12x7x64xf32>, tensor<12x64x7xf32>) outs(%init : tensor<12x7x7xf32>) -> tensor<12x7x7xf32>
  return %m : tensor<12x7x7xf32>
}
