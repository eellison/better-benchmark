class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[16384, 1, 32][32, 32, 1]cuda:0", primals_3: "f32[16384, 1, 32][32, 32, 1]cuda:0", view_1: "bf16[16384, 128, 64][8192, 64, 1]cuda:0", clone_1: "bf16[16384, 16, 64][1024, 64, 1]cuda:0", rsqrt: "f32[16384, 128, 1][128, 1, 1]cuda:0", rsqrt_1: "f32[16384, 16, 1][16, 1, 1]cuda:0", tangents_1: "bf16[16384, 128, 64][8192, 64, 1]cuda:0", tangents_2: "bf16[16384, 16, 64][1024, 64, 1]cuda:0", tangents_3: "bf16[16384, 16, 64][1024, 64, 1]cuda:0"):
        # No stacktrace found for following nodes
        view_16: "i32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.view.dtype(tangents_2, torch.int32);  tangents_2 = None
        bitwise_left_shift_4: "i32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(view_16, 16)
        view_17: "f32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.view.dtype(bitwise_left_shift_4, torch.float32);  bitwise_left_shift_4 = None
        bitwise_and_4: "i32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.bitwise_and.Scalar(view_16, -65536);  view_16 = None
        view_18: "f32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.view.dtype(bitwise_and_4, torch.float32);  bitwise_and_4 = None
        mul_11: "f32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_17, primals_1)
        neg: "f32[16384, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.neg.default(primals_3);  primals_3 = None
        mul_12: "f32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_18, neg)
        sub_2: "f32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_11, mul_12);  mul_11 = mul_12 = None
        convert_element_type_12: "bf16[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.prims.convert_element_type.default(sub_2, torch.bfloat16);  sub_2 = None
        mul_13: "f32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_17, neg);  view_17 = None
        mul_14: "f32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_18, primals_1);  view_18 = None
        add_4: "f32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_13, mul_14);  mul_13 = mul_14 = None
        convert_element_type_13: "bf16[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_4, torch.bfloat16);  add_4 = None
        view_19: "i16[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.view.dtype(convert_element_type_12, torch.int16);  convert_element_type_12 = None
        convert_element_type_14: "i32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_19, torch.int32);  view_19 = None
        bitwise_and_5: "i32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.bitwise_and.Scalar(convert_element_type_14, 65535);  convert_element_type_14 = None
        view_20: "i16[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.view.dtype(convert_element_type_13, torch.int16);  convert_element_type_13 = None
        convert_element_type_15: "i32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_20, torch.int32);  view_20 = None
        bitwise_left_shift_5: "i32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(convert_element_type_15, 16);  convert_element_type_15 = None
        bitwise_or_2: "i32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.bitwise_or.Tensor(bitwise_and_5, bitwise_left_shift_5);  bitwise_and_5 = bitwise_left_shift_5 = None
        view_21: "bf16[16384, 16, 64][1024, 64, 1]cuda:0" = torch.ops.aten.view.dtype(bitwise_or_2, torch.bfloat16);  bitwise_or_2 = None
        view_22: "i32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.view.dtype(tangents_1, torch.int32);  tangents_1 = None
        bitwise_left_shift_6: "i32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(view_22, 16)
        view_23: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.view.dtype(bitwise_left_shift_6, torch.float32);  bitwise_left_shift_6 = None
        bitwise_and_6: "i32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.bitwise_and.Scalar(view_22, -65536);  view_22 = None
        view_24: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.view.dtype(bitwise_and_6, torch.float32);  bitwise_and_6 = None
        mul_15: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_23, primals_1)
        mul_16: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_24, neg)
        sub_3: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_15, mul_16);  mul_15 = mul_16 = None
        convert_element_type_16: "bf16[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.prims.convert_element_type.default(sub_3, torch.bfloat16);  sub_3 = None
        mul_17: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_23, neg);  view_23 = neg = None
        mul_18: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_24, primals_1);  view_24 = primals_1 = None
        add_5: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_17, mul_18);  mul_17 = mul_18 = None
        convert_element_type_17: "bf16[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_5, torch.bfloat16);  add_5 = None
        view_25: "i16[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.view.dtype(convert_element_type_16, torch.int16);  convert_element_type_16 = None
        convert_element_type_18: "i32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_25, torch.int32);  view_25 = None
        bitwise_and_7: "i32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.bitwise_and.Scalar(convert_element_type_18, 65535);  convert_element_type_18 = None
        view_26: "i16[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.view.dtype(convert_element_type_17, torch.int16);  convert_element_type_17 = None
        convert_element_type_19: "i32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_26, torch.int32);  view_26 = None
        bitwise_left_shift_7: "i32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(convert_element_type_19, 16);  convert_element_type_19 = None
        bitwise_or_3: "i32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.bitwise_or.Tensor(bitwise_and_7, bitwise_left_shift_7);  bitwise_and_7 = bitwise_left_shift_7 = None
        view_27: "bf16[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.aten.view.dtype(bitwise_or_3, torch.bfloat16);  bitwise_or_3 = None
        convert_element_type_20: "f32[16384, 16, 64][1024, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_21, torch.float32);  view_21 = None
        convert_element_type_2: "f32[16384, 16, 64][1024, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(clone_1, torch.float32);  clone_1 = None
        mul_19: "f32[16384, 16, 64][1024, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_2, rsqrt_1);  convert_element_type_2 = None
        mul_20: "f32[16384, 16, 64][1024, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_19, convert_element_type_20)
        sum_1: "f32[16384, 16, 1][16, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_20, [2], True);  mul_20 = None
        div: "f32[16384, 16, 64][1024, 64, 1]cuda:0" = torch.ops.aten.div.Tensor(mul_19, 64);  mul_19 = None
        mul_21: "f32[16384, 16, 64][1024, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(div, sum_1);  div = sum_1 = None
        sub_4: "f32[16384, 16, 64][1024, 64, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type_20, mul_21);  convert_element_type_20 = mul_21 = None
        mul_22: "f32[16384, 16, 64][1024, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub_4, rsqrt_1);  sub_4 = rsqrt_1 = None
        convert_element_type_22: "bf16[16384, 16, 64][1024, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_22, torch.bfloat16);  mul_22 = None
        mul_23: "bf16[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_27, 5.4730064863875);  view_27 = None
        convert_element_type_23: "f32[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_23, torch.float32);  mul_23 = None
        convert_element_type: "f32[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_1, torch.float32);  view_1 = None
        mul_24: "f32[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        mul_25: "f32[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_24, convert_element_type_23)
        sum_2: "f32[16384, 128, 1][128, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_25, [2], True);  mul_25 = None
        div_1: "f32[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.aten.div.Tensor(mul_24, 64);  mul_24 = None
        mul_26: "f32[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(div_1, sum_2);  div_1 = sum_2 = None
        sub_5: "f32[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type_23, mul_26);  convert_element_type_23 = mul_26 = None
        mul_27: "f32[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub_5, rsqrt);  sub_5 = rsqrt = None
        convert_element_type_25: "bf16[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_27, torch.bfloat16);  mul_27 = None
        view_28: "bf16[16384, 16, 1, 64][1024, 64, 64, 1]cuda:0" = torch.ops.aten.reshape.default(tangents_3, [16384, 16, 1, 64]);  tangents_3 = None
        view_29: "bf16[16384, 16, 1, 64][1024, 64, 64, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_22, [16384, 16, 1, 64]);  convert_element_type_22 = None
        view_30: "bf16[16384, 16, 8, 64][8192, 512, 64, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_25, [16384, 16, 8, 64]);  convert_element_type_25 = None
        cat: "bf16[16384, 16, 10, 64][10240, 640, 64, 1]cuda:0" = torch.ops.aten.cat.default([view_30, view_29, view_28], 2);  view_30 = view_29 = view_28 = None
        view_31: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.reshape.default(cat, [16384, 10240]);  cat = None
        return (None, view_31, None)
