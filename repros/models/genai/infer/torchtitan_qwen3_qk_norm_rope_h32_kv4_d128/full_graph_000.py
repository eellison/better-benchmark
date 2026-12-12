class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "bf16[128][1]cuda:0", arg1_1: "bf16[65536, 5120][5120, 1]cuda:0", arg2_1: "bf16[128][1]cuda:0", arg3_1: "f32[65536, 1, 256][256, 256, 1]cuda:0"):
        # No stacktrace found for following nodes
        view: "bf16[65536, 4, 10, 128][5120, 1280, 128, 1]cuda:0" = torch.ops.aten.reshape.default(arg1_1, [65536, 4, 10, 128]);  arg1_1 = None
        split_with_sizes = torch.ops.aten.split_with_sizes.default(view, [8, 1, 1], -2);  view = None
        getitem: "bf16[65536, 4, 8, 128][5120, 1280, 128, 1]cuda:0" = split_with_sizes[0]
        getitem_1: "bf16[65536, 4, 1, 128][5120, 1280, 128, 1]cuda:0" = split_with_sizes[1]
        getitem_2: "bf16[65536, 4, 1, 128][5120, 1280, 128, 1]cuda:0" = split_with_sizes[2];  split_with_sizes = None
        split = torch.ops.aten.split.Tensor(arg3_1, 128, -1);  arg3_1 = None
        getitem_3: "f32[65536, 1, 128][256, 256, 1]cuda:0" = split[0]
        getitem_4: "f32[65536, 1, 128][256, 256, 1]cuda:0" = split[1];  split = None
        clone: "bf16[65536, 4, 8, 128][4096, 1024, 128, 1]cuda:0" = torch.ops.aten.clone.default(getitem, memory_format = torch.contiguous_format);  getitem = None
        view_1: "bf16[65536, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.reshape.default(clone, [65536, 32, 128]);  clone = None
        convert_element_type: "f32[65536, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_1, torch.float32);  view_1 = None
        pow_1: "f32[65536, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 2)
        mean: "f32[65536, 32, 1][32, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_1, [2], True);  pow_1 = None
        add: "f32[65536, 32, 1][32, 1, 1]cuda:0" = torch.ops.aten.add.Scalar(mean, 1e-06);  mean = None
        rsqrt: "f32[65536, 32, 1][32, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[65536, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = rsqrt = None
        mul_1: "f32[65536, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul, arg0_1);  mul = arg0_1 = None
        convert_element_type_1: "bf16[65536, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_1, torch.bfloat16);  mul_1 = None
        convert_element_type_5: "f32[65536, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(convert_element_type_1, torch.float32)
        split_1 = torch.ops.aten.split.Tensor(convert_element_type_5, 64, -1);  convert_element_type_5 = None
        getitem_5: "f32[65536, 32, 64][4096, 128, 1]cuda:0" = split_1[0]
        getitem_6: "f32[65536, 32, 64][4096, 128, 1]cuda:0" = split_1[1];  split_1 = None
        view_2: "bf16[65536, 4, 128][5120, 1280, 1]cuda:0" = torch.ops.aten.reshape.default(getitem_1, [65536, 4, 128]);  getitem_1 = None
        clone_1: "bf16[65536, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.clone.default(view_2, memory_format = torch.contiguous_format);  view_2 = None
        convert_element_type_2: "f32[65536, 4, 128][512, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(clone_1, torch.float32);  clone_1 = None
        pow_2: "f32[65536, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_2, 2)
        mean_1: "f32[65536, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_2, [2], True);  pow_2 = None
        add_1: "f32[65536, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.add.Scalar(mean_1, 1e-06);  mean_1 = None
        rsqrt_1: "f32[65536, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_1);  add_1 = None
        mul_2: "f32[65536, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_2, rsqrt_1);  convert_element_type_2 = rsqrt_1 = None
        mul_3: "f32[65536, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_2, arg2_1);  mul_2 = arg2_1 = None
        convert_element_type_3: "bf16[65536, 4, 128][512, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_3, torch.bfloat16);  mul_3 = None
        convert_element_type_7: "f32[65536, 4, 128][512, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(convert_element_type_3, torch.float32)
        split_2 = torch.ops.aten.split.Tensor(convert_element_type_7, 64, -1);  convert_element_type_7 = None
        getitem_7: "f32[65536, 4, 64][512, 128, 1]cuda:0" = split_2[0]
        getitem_8: "f32[65536, 4, 64][512, 128, 1]cuda:0" = split_2[1];  split_2 = None
        convert_element_type_4: "f32[65536, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(convert_element_type_1, torch.float32);  convert_element_type_1 = None
        mul_4: "f32[65536, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_4, getitem_3);  convert_element_type_4 = None
        neg: "f32[65536, 32, 64][2048, 64, 1]cuda:0" = torch.ops.aten.neg.default(getitem_6);  getitem_6 = None
        cat: "f32[65536, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.cat.default([neg, getitem_5], -1);  neg = getitem_5 = None
        mul_5: "f32[65536, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(cat, getitem_4);  cat = None
        add_2: "f32[65536, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_4, mul_5);  mul_4 = mul_5 = None
        convert_element_type_8: "bf16[65536, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_2, torch.bfloat16);  add_2 = None
        convert_element_type_6: "f32[65536, 4, 128][512, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(convert_element_type_3, torch.float32);  convert_element_type_3 = None
        mul_6: "f32[65536, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_6, getitem_3);  convert_element_type_6 = getitem_3 = None
        neg_1: "f32[65536, 4, 64][256, 64, 1]cuda:0" = torch.ops.aten.neg.default(getitem_8);  getitem_8 = None
        cat_1: "f32[65536, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.cat.default([neg_1, getitem_7], -1);  neg_1 = getitem_7 = None
        mul_7: "f32[65536, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(cat_1, getitem_4);  cat_1 = getitem_4 = None
        add_3: "f32[65536, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_6, mul_7);  mul_6 = mul_7 = None
        convert_element_type_9: "bf16[65536, 4, 128][512, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_3, torch.bfloat16);  add_3 = None
        view_3: "bf16[65536, 4, 128][5120, 1280, 1]cuda:0" = torch.ops.aten.reshape.default(getitem_2, [65536, 4, 128]);  getitem_2 = None
        clone_2: "bf16[65536, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.clone.default(view_3, memory_format = torch.contiguous_format);  view_3 = None
        return (convert_element_type_8, convert_element_type_9, clone_2)
