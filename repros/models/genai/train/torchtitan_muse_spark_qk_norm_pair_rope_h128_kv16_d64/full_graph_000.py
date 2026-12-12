class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[16384, 1, 32][32, 32, 1]cuda:0", primals_2: "bf16[16384, 10240][10240, 1]cuda:0", primals_3: "f32[16384, 1, 32][32, 32, 1]cuda:0"):
        # No stacktrace found for following nodes
        view: "bf16[16384, 16, 10, 64][10240, 640, 64, 1]cuda:0" = torch.ops.aten.reshape.default(primals_2, [16384, 16, 10, 64]);  primals_2 = None
        split_with_sizes = torch.ops.aten.split_with_sizes.default(view, [8, 1, 1], -2);  view = None
        getitem: "bf16[16384, 16, 8, 64][10240, 640, 64, 1]cuda:0" = split_with_sizes[0]
        getitem_1: "bf16[16384, 16, 1, 64][10240, 640, 64, 1]cuda:0" = split_with_sizes[1]
        getitem_2: "bf16[16384, 16, 1, 64][10240, 640, 64, 1]cuda:0" = split_with_sizes[2];  split_with_sizes = None
        clone: "bf16[16384, 16, 8, 64][8192, 512, 64, 1]cuda:0" = torch.ops.aten.clone.default(getitem, memory_format = torch.contiguous_format);  getitem = None
        view_1: "bf16[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.aten.reshape.default(clone, [16384, 128, 64]);  clone = None
        view_2: "bf16[16384, 16, 64][10240, 640, 1]cuda:0" = torch.ops.aten.reshape.default(getitem_1, [16384, 16, 64]);  getitem_1 = None
        clone_1: "bf16[16384, 16, 64][1024, 64, 1]cuda:0" = torch.ops.aten.clone.default(view_2, memory_format = torch.contiguous_format);  view_2 = None
        view_3: "bf16[16384, 16, 64][10240, 640, 1]cuda:0" = torch.ops.aten.reshape.default(getitem_2, [16384, 16, 64]);  getitem_2 = None
        clone_2: "bf16[16384, 16, 64][1024, 64, 1]cuda:0" = torch.ops.aten.clone.default(view_3, memory_format = torch.contiguous_format);  view_3 = None
        convert_element_type: "f32[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_1, torch.float32)
        pow_1: "f32[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 2)
        mean: "f32[16384, 128, 1][128, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_1, [2], True);  pow_1 = None
        add: "f32[16384, 128, 1][128, 1, 1]cuda:0" = torch.ops.aten.add.Scalar(mean, 1e-05);  mean = None
        rsqrt: "f32[16384, 128, 1][128, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        convert_element_type_1: "bf16[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul, torch.bfloat16);  mul = None
        mul_1: "bf16[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_1, 5.4730064863875);  convert_element_type_1 = None
        convert_element_type_2: "f32[16384, 16, 64][1024, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(clone_1, torch.float32)
        pow_2: "f32[16384, 16, 64][1024, 64, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_2, 2)
        mean_1: "f32[16384, 16, 1][16, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_2, [2], True);  pow_2 = None
        add_1: "f32[16384, 16, 1][16, 1, 1]cuda:0" = torch.ops.aten.add.Scalar(mean_1, 1e-05);  mean_1 = None
        rsqrt_1: "f32[16384, 16, 1][16, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_1);  add_1 = None
        mul_2: "f32[16384, 16, 64][1024, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_2, rsqrt_1);  convert_element_type_2 = None
        convert_element_type_3: "bf16[16384, 16, 64][1024, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_2, torch.bfloat16);  mul_2 = None
        view_4: "i32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.view.dtype(mul_1, torch.int32);  mul_1 = None
        bitwise_left_shift: "i32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(view_4, 16)
        view_5: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.view.dtype(bitwise_left_shift, torch.float32);  bitwise_left_shift = None
        bitwise_and: "i32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.bitwise_and.Scalar(view_4, -65536);  view_4 = None
        view_6: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.view.dtype(bitwise_and, torch.float32);  bitwise_and = None
        mul_3: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_5, primals_1)
        mul_4: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_6, primals_3)
        sub: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_3, mul_4);  mul_3 = mul_4 = None
        convert_element_type_4: "bf16[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.prims.convert_element_type.default(sub, torch.bfloat16);  sub = None
        mul_5: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_5, primals_3);  view_5 = None
        mul_6: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_6, primals_1);  view_6 = None
        add_2: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_5, mul_6);  mul_5 = mul_6 = None
        convert_element_type_5: "bf16[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_2, torch.bfloat16);  add_2 = None
        view_7: "i16[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.view.dtype(convert_element_type_4, torch.int16);  convert_element_type_4 = None
        convert_element_type_6: "i32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_7, torch.int32);  view_7 = None
        bitwise_and_1: "i32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.bitwise_and.Scalar(convert_element_type_6, 65535);  convert_element_type_6 = None
        view_8: "i16[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.view.dtype(convert_element_type_5, torch.int16);  convert_element_type_5 = None
        convert_element_type_7: "i32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_8, torch.int32);  view_8 = None
        bitwise_left_shift_1: "i32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(convert_element_type_7, 16);  convert_element_type_7 = None
        bitwise_or: "i32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.bitwise_or.Tensor(bitwise_and_1, bitwise_left_shift_1);  bitwise_and_1 = bitwise_left_shift_1 = None
        view_9: "bf16[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.aten.view.dtype(bitwise_or, torch.bfloat16);  bitwise_or = None
        view_10: "i32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.view.dtype(convert_element_type_3, torch.int32);  convert_element_type_3 = None
        bitwise_left_shift_2: "i32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(view_10, 16)
        view_11: "f32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.view.dtype(bitwise_left_shift_2, torch.float32);  bitwise_left_shift_2 = None
        bitwise_and_2: "i32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.bitwise_and.Scalar(view_10, -65536);  view_10 = None
        view_12: "f32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.view.dtype(bitwise_and_2, torch.float32);  bitwise_and_2 = None
        mul_7: "f32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_11, primals_1)
        mul_8: "f32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_12, primals_3)
        sub_1: "f32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_7, mul_8);  mul_7 = mul_8 = None
        convert_element_type_8: "bf16[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.prims.convert_element_type.default(sub_1, torch.bfloat16);  sub_1 = None
        mul_9: "f32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_11, primals_3);  view_11 = None
        mul_10: "f32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_12, primals_1);  view_12 = None
        add_3: "f32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_9, mul_10);  mul_9 = mul_10 = None
        convert_element_type_9: "bf16[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_3, torch.bfloat16);  add_3 = None
        view_13: "i16[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.view.dtype(convert_element_type_8, torch.int16);  convert_element_type_8 = None
        convert_element_type_10: "i32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_13, torch.int32);  view_13 = None
        bitwise_and_3: "i32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.bitwise_and.Scalar(convert_element_type_10, 65535);  convert_element_type_10 = None
        view_14: "i16[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.view.dtype(convert_element_type_9, torch.int16);  convert_element_type_9 = None
        convert_element_type_11: "i32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_14, torch.int32);  view_14 = None
        bitwise_left_shift_3: "i32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(convert_element_type_11, 16);  convert_element_type_11 = None
        bitwise_or_1: "i32[16384, 16, 32][512, 32, 1]cuda:0" = torch.ops.aten.bitwise_or.Tensor(bitwise_and_3, bitwise_left_shift_3);  bitwise_and_3 = bitwise_left_shift_3 = None
        view_15: "bf16[16384, 16, 64][1024, 64, 1]cuda:0" = torch.ops.aten.view.dtype(bitwise_or_1, torch.bfloat16);  bitwise_or_1 = None
        return (view_9, view_15, clone_2, primals_1, primals_3, view_1, clone_1, rsqrt, rsqrt_1)
