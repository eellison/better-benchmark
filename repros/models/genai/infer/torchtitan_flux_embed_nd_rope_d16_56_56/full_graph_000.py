class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "f32[2, 1536, 3][4608, 3, 1]cuda:0"):
        # No stacktrace found for following nodes
        select: "f32[2, 1536][4608, 3]cuda:0" = torch.ops.aten.select.int(arg0_1, 2, 0)
        unsqueeze: "f32[2, 1536, 1][4608, 3, 1]cuda:0" = torch.ops.aten.unsqueeze.default(select, 2);  select = None
        permute: "f32[2, 1536, 1][4608, 3, 1]cuda:0" = torch.ops.aten.permute.default(unsqueeze, [0, 1, 2]);  unsqueeze = None
        iota: "i64[8][1]cuda:0" = torch.ops.prims.iota.default(8, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        mul: "i64[8][1]cuda:0" = torch.ops.aten.mul.Tensor(iota, 2);  iota = None
        convert_element_type: "f32[8][1]cuda:0" = torch.ops.prims.convert_element_type.default(mul, torch.float32);  mul = None
        div: "f32[8][1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type, 16);  convert_element_type = None
        pow_1: "f32[8][1]cuda:0" = torch.ops.aten.pow.Scalar(10000, div);  div = None
        reciprocal: "f32[8][1]cuda:0" = torch.ops.aten.reciprocal.default(pow_1);  pow_1 = None
        unsqueeze_1: "f32[8, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(reciprocal, 1);  reciprocal = None
        unsqueeze_2: "f32[8, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(unsqueeze_1, 2);  unsqueeze_1 = None
        permute_1: "f32[1, 1, 8][1, 1, 1]cuda:0" = torch.ops.aten.permute.default(unsqueeze_2, [1, 2, 0]);  unsqueeze_2 = None
        mul_2: "f32[2, 1536, 8][12288, 8, 1]cuda:0" = torch.ops.aten.mul.Tensor(permute, permute_1);  permute = permute_1 = None
        cos: "f32[2, 1536, 8][12288, 8, 1]cuda:0" = torch.ops.aten.cos.default(mul_2)
        unsqueeze_3: "f32[2, 1536, 8, 1][12288, 8, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(cos, 3);  cos = None
        sin: "f32[2, 1536, 8][12288, 8, 1]cuda:0" = torch.ops.aten.sin.default(mul_2)
        neg: "f32[2, 1536, 8][12288, 8, 1]cuda:0" = torch.ops.aten.neg.default(sin);  sin = None
        unsqueeze_4: "f32[2, 1536, 8, 1][12288, 8, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(neg, 3);  neg = None
        sin_1: "f32[2, 1536, 8][12288, 8, 1]cuda:0" = torch.ops.aten.sin.default(mul_2)
        unsqueeze_5: "f32[2, 1536, 8, 1][12288, 8, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(sin_1, 3);  sin_1 = None
        cos_1: "f32[2, 1536, 8][12288, 8, 1]cuda:0" = torch.ops.aten.cos.default(mul_2);  mul_2 = None
        unsqueeze_6: "f32[2, 1536, 8, 1][12288, 8, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(cos_1, 3);  cos_1 = None
        cat: "f32[2, 1536, 8, 4][49152, 32, 4, 1]cuda:0" = torch.ops.aten.cat.default([unsqueeze_3, unsqueeze_4, unsqueeze_5, unsqueeze_6], -1);  unsqueeze_3 = unsqueeze_4 = unsqueeze_5 = unsqueeze_6 = None
        view: "f32[2, 1536, 8, 2, 2][49152, 32, 4, 2, 1]cuda:0" = torch.ops.aten.reshape.default(cat, [2, 1536, 8, 2, 2]);  cat = None
        select_1: "f32[2, 1536][4608, 3]cuda:0" = torch.ops.aten.select.int(arg0_1, 2, 1)
        unsqueeze_7: "f32[2, 1536, 1][4608, 3, 1]cuda:0" = torch.ops.aten.unsqueeze.default(select_1, 2);  select_1 = None
        permute_2: "f32[2, 1536, 1][4608, 3, 1]cuda:0" = torch.ops.aten.permute.default(unsqueeze_7, [0, 1, 2]);  unsqueeze_7 = None
        iota_1: "i64[28][1]cuda:0" = torch.ops.prims.iota.default(28, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        mul_3: "i64[28][1]cuda:0" = torch.ops.aten.mul.Tensor(iota_1, 2);  iota_1 = None
        convert_element_type_1: "f32[28][1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_3, torch.float32);  mul_3 = None
        div_1: "f32[28][1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_1, 56);  convert_element_type_1 = None
        pow_2: "f32[28][1]cuda:0" = torch.ops.aten.pow.Scalar(10000, div_1);  div_1 = None
        reciprocal_1: "f32[28][1]cuda:0" = torch.ops.aten.reciprocal.default(pow_2);  pow_2 = None
        unsqueeze_8: "f32[28, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(reciprocal_1, 1);  reciprocal_1 = None
        unsqueeze_9: "f32[28, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(unsqueeze_8, 2);  unsqueeze_8 = None
        permute_3: "f32[1, 1, 28][1, 1, 1]cuda:0" = torch.ops.aten.permute.default(unsqueeze_9, [1, 2, 0]);  unsqueeze_9 = None
        mul_5: "f32[2, 1536, 28][43008, 28, 1]cuda:0" = torch.ops.aten.mul.Tensor(permute_2, permute_3);  permute_2 = permute_3 = None
        cos_2: "f32[2, 1536, 28][43008, 28, 1]cuda:0" = torch.ops.aten.cos.default(mul_5)
        unsqueeze_10: "f32[2, 1536, 28, 1][43008, 28, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(cos_2, 3);  cos_2 = None
        sin_2: "f32[2, 1536, 28][43008, 28, 1]cuda:0" = torch.ops.aten.sin.default(mul_5)
        neg_1: "f32[2, 1536, 28][43008, 28, 1]cuda:0" = torch.ops.aten.neg.default(sin_2);  sin_2 = None
        unsqueeze_11: "f32[2, 1536, 28, 1][43008, 28, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(neg_1, 3);  neg_1 = None
        sin_3: "f32[2, 1536, 28][43008, 28, 1]cuda:0" = torch.ops.aten.sin.default(mul_5)
        unsqueeze_12: "f32[2, 1536, 28, 1][43008, 28, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(sin_3, 3);  sin_3 = None
        cos_3: "f32[2, 1536, 28][43008, 28, 1]cuda:0" = torch.ops.aten.cos.default(mul_5);  mul_5 = None
        unsqueeze_13: "f32[2, 1536, 28, 1][43008, 28, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(cos_3, 3);  cos_3 = None
        cat_1: "f32[2, 1536, 28, 4][172032, 112, 4, 1]cuda:0" = torch.ops.aten.cat.default([unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_13], -1);  unsqueeze_10 = unsqueeze_11 = unsqueeze_12 = unsqueeze_13 = None
        view_1: "f32[2, 1536, 28, 2, 2][172032, 112, 4, 2, 1]cuda:0" = torch.ops.aten.reshape.default(cat_1, [2, 1536, 28, 2, 2]);  cat_1 = None
        select_2: "f32[2, 1536][4608, 3]cuda:0" = torch.ops.aten.select.int(arg0_1, 2, 2);  arg0_1 = None
        unsqueeze_14: "f32[2, 1536, 1][4608, 3, 1]cuda:0" = torch.ops.aten.unsqueeze.default(select_2, 2);  select_2 = None
        permute_4: "f32[2, 1536, 1][4608, 3, 1]cuda:0" = torch.ops.aten.permute.default(unsqueeze_14, [0, 1, 2]);  unsqueeze_14 = None
        iota_2: "i64[28][1]cuda:0" = torch.ops.prims.iota.default(28, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        mul_6: "i64[28][1]cuda:0" = torch.ops.aten.mul.Tensor(iota_2, 2);  iota_2 = None
        convert_element_type_2: "f32[28][1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_6, torch.float32);  mul_6 = None
        div_2: "f32[28][1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_2, 56);  convert_element_type_2 = None
        pow_3: "f32[28][1]cuda:0" = torch.ops.aten.pow.Scalar(10000, div_2);  div_2 = None
        reciprocal_2: "f32[28][1]cuda:0" = torch.ops.aten.reciprocal.default(pow_3);  pow_3 = None
        unsqueeze_15: "f32[28, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(reciprocal_2, 1);  reciprocal_2 = None
        unsqueeze_16: "f32[28, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(unsqueeze_15, 2);  unsqueeze_15 = None
        permute_5: "f32[1, 1, 28][1, 1, 1]cuda:0" = torch.ops.aten.permute.default(unsqueeze_16, [1, 2, 0]);  unsqueeze_16 = None
        mul_8: "f32[2, 1536, 28][43008, 28, 1]cuda:0" = torch.ops.aten.mul.Tensor(permute_4, permute_5);  permute_4 = permute_5 = None
        cos_4: "f32[2, 1536, 28][43008, 28, 1]cuda:0" = torch.ops.aten.cos.default(mul_8)
        unsqueeze_17: "f32[2, 1536, 28, 1][43008, 28, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(cos_4, 3);  cos_4 = None
        sin_4: "f32[2, 1536, 28][43008, 28, 1]cuda:0" = torch.ops.aten.sin.default(mul_8)
        neg_2: "f32[2, 1536, 28][43008, 28, 1]cuda:0" = torch.ops.aten.neg.default(sin_4);  sin_4 = None
        unsqueeze_18: "f32[2, 1536, 28, 1][43008, 28, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(neg_2, 3);  neg_2 = None
        sin_5: "f32[2, 1536, 28][43008, 28, 1]cuda:0" = torch.ops.aten.sin.default(mul_8)
        unsqueeze_19: "f32[2, 1536, 28, 1][43008, 28, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(sin_5, 3);  sin_5 = None
        cos_5: "f32[2, 1536, 28][43008, 28, 1]cuda:0" = torch.ops.aten.cos.default(mul_8);  mul_8 = None
        unsqueeze_20: "f32[2, 1536, 28, 1][43008, 28, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(cos_5, 3);  cos_5 = None
        cat_2: "f32[2, 1536, 28, 4][172032, 112, 4, 1]cuda:0" = torch.ops.aten.cat.default([unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20], -1);  unsqueeze_17 = unsqueeze_18 = unsqueeze_19 = unsqueeze_20 = None
        view_2: "f32[2, 1536, 28, 2, 2][172032, 112, 4, 2, 1]cuda:0" = torch.ops.aten.reshape.default(cat_2, [2, 1536, 28, 2, 2]);  cat_2 = None
        cat_3: "f32[2, 1536, 64, 2, 2][393216, 256, 4, 2, 1]cuda:0" = torch.ops.aten.cat.default([view, view_1, view_2], -3);  view = view_1 = view_2 = None
        unsqueeze_21: "f32[2, 1536, 1, 64, 2, 2][393216, 256, 256, 4, 2, 1]cuda:0" = torch.ops.aten.unsqueeze.default(cat_3, 2);  cat_3 = None
        return (unsqueeze_21,)
