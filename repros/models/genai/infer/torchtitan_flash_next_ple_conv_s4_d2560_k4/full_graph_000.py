class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "bf16[16384, 10240][10240, 1]cuda:0", arg1_1: "bf16[10240, 1, 4][4, 4, 1]cuda:0", arg2_1: "bf16[16384, 10240][10240, 1]cuda:0", arg3_1: "i64[16384][1]cuda:0"):
        # No stacktrace found for following nodes
        iota: "i64[16384][1]cuda:0" = torch.ops.prims.iota.default(16384, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        sub: "i64[16384][1]cuda:0" = torch.ops.aten.sub.Tensor(iota, 9)
        clamp_min: "i64[16384][1]cuda:0" = torch.ops.aten.clamp_min.default(sub, 0)
        index: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.index.Tensor(arg2_1, [clamp_min]);  clamp_min = None
        convert_element_type: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(index, torch.float32);  index = None
        ge: "b8[16384][1]cuda:0" = torch.ops.aten.ge.Tensor(sub, arg3_1);  sub = None
        unsqueeze: "b8[16384, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(ge, -1);  ge = None
        mul: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, unsqueeze);  convert_element_type = unsqueeze = None
        select: "bf16[10240, 4][4, 1]cuda:0" = torch.ops.aten.select.int(arg1_1, 1, 0)
        select_1: "bf16[10240][4]cuda:0" = torch.ops.aten.select.int(select, 1, 0);  select = None
        convert_element_type_1: "f32[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(select_1, torch.float32);  select_1 = None
        mul_1: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul, convert_element_type_1);  mul = convert_element_type_1 = None
        sub_1: "i64[16384][1]cuda:0" = torch.ops.aten.sub.Tensor(iota, 6)
        clamp_min_1: "i64[16384][1]cuda:0" = torch.ops.aten.clamp_min.default(sub_1, 0)
        index_1: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.index.Tensor(arg2_1, [clamp_min_1]);  clamp_min_1 = None
        convert_element_type_2: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(index_1, torch.float32);  index_1 = None
        ge_1: "b8[16384][1]cuda:0" = torch.ops.aten.ge.Tensor(sub_1, arg3_1);  sub_1 = None
        unsqueeze_1: "b8[16384, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(ge_1, -1);  ge_1 = None
        mul_2: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_2, unsqueeze_1);  convert_element_type_2 = unsqueeze_1 = None
        select_2: "bf16[10240, 4][4, 1]cuda:0" = torch.ops.aten.select.int(arg1_1, 1, 0)
        select_3: "bf16[10240][4]cuda:0" = torch.ops.aten.select.int(select_2, 1, 1);  select_2 = None
        convert_element_type_3: "f32[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(select_3, torch.float32);  select_3 = None
        mul_3: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_2, convert_element_type_3);  mul_2 = convert_element_type_3 = None
        add: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_1, mul_3);  mul_1 = mul_3 = None
        sub_2: "i64[16384][1]cuda:0" = torch.ops.aten.sub.Tensor(iota, 3)
        clamp_min_2: "i64[16384][1]cuda:0" = torch.ops.aten.clamp_min.default(sub_2, 0)
        index_2: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.index.Tensor(arg2_1, [clamp_min_2]);  clamp_min_2 = None
        convert_element_type_4: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(index_2, torch.float32);  index_2 = None
        ge_2: "b8[16384][1]cuda:0" = torch.ops.aten.ge.Tensor(sub_2, arg3_1);  sub_2 = None
        unsqueeze_2: "b8[16384, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(ge_2, -1);  ge_2 = None
        mul_4: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_4, unsqueeze_2);  convert_element_type_4 = unsqueeze_2 = None
        select_4: "bf16[10240, 4][4, 1]cuda:0" = torch.ops.aten.select.int(arg1_1, 1, 0)
        select_5: "bf16[10240][4]cuda:0" = torch.ops.aten.select.int(select_4, 1, 2);  select_4 = None
        convert_element_type_5: "f32[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(select_5, torch.float32);  select_5 = None
        mul_5: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_4, convert_element_type_5);  mul_4 = convert_element_type_5 = None
        add_1: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.add.Tensor(add, mul_5);  add = mul_5 = None
        clamp_min_3: "i64[16384][1]cuda:0" = torch.ops.aten.clamp_min.default(iota, 0)
        index_3: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.index.Tensor(arg2_1, [clamp_min_3]);  arg2_1 = clamp_min_3 = None
        convert_element_type_6: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(index_3, torch.float32);  index_3 = None
        ge_3: "b8[16384][1]cuda:0" = torch.ops.aten.ge.Tensor(iota, arg3_1);  iota = arg3_1 = None
        unsqueeze_3: "b8[16384, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(ge_3, -1);  ge_3 = None
        mul_6: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_6, unsqueeze_3);  convert_element_type_6 = unsqueeze_3 = None
        select_6: "bf16[10240, 4][4, 1]cuda:0" = torch.ops.aten.select.int(arg1_1, 1, 0);  arg1_1 = None
        select_7: "bf16[10240][4]cuda:0" = torch.ops.aten.select.int(select_6, 1, 3);  select_6 = None
        convert_element_type_7: "f32[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(select_7, torch.float32);  select_7 = None
        mul_7: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_6, convert_element_type_7);  mul_6 = convert_element_type_7 = None
        add_2: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.add.Tensor(add_1, mul_7);  add_1 = mul_7 = None
        convert_element_type_8: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_2, torch.bfloat16);  add_2 = None
        convert_element_type_9: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(convert_element_type_8, torch.float32);  convert_element_type_8 = None
        neg: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type_9)
        exp: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.exp.default(neg);  neg = None
        add_3: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_9, add_3);  convert_element_type_9 = add_3 = None
        convert_element_type_10: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div, torch.bfloat16);  div = None
        add_4: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.add.Tensor(arg0_1, convert_element_type_10);  arg0_1 = convert_element_type_10 = None
        return (add_4,)
