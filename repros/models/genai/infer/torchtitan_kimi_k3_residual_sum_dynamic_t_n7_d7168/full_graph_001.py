class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "Sym(s32)", arg1_1: "f32[s32, 8][8, 1]cuda:0", arg2_1: "bf16[s32, 7, 7168][50176, 7168, 1]cuda:0", arg3_1: "bf16[s32, 7168][7168, 1]cuda:0"):
        # No stacktrace found for following nodes
        amax: "f32[s32, 1][1, 1]cuda:0" = torch.ops.aten.amax.default(arg1_1, [-1], True)
        sub: "f32[s32, 8][8, 1]cuda:0" = torch.ops.aten.sub.Tensor(arg1_1, amax);  arg1_1 = amax = None
        exp: "f32[s32, 8][8, 1]cuda:0" = torch.ops.aten.exp.default(sub);  sub = None
        sum_1: "f32[s32, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div: "f32[s32, 8][8, 1]cuda:0" = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        slice_2: "f32[s32, 7][8, 1]cuda:0" = torch.ops.aten.slice.Tensor(div, 1, 0, -1)
        unsqueeze: "f32[s32, 7, 1][8, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_2, 2);  slice_2 = None
        convert_element_type: "f32[s32, 7, 7168][50176, 7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg2_1, torch.float32);  arg2_1 = None
        mul_2: "f32[s32, 7, 7168][50176, 7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(unsqueeze, convert_element_type);  unsqueeze = convert_element_type = None
        sum_2: "f32[s32, 7168][7168, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_2, [1]);  mul_2 = None
        slice_4: "f32[s32, 1][8, 1]cuda:0" = torch.ops.aten.slice.Tensor(div, 1, -1, 9223372036854775807);  div = None
        convert_element_type_1: "f32[s32, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg3_1, torch.float32);  arg3_1 = None
        mul_3: "f32[s32, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_4, convert_element_type_1);  slice_4 = convert_element_type_1 = None
        add: "f32[s32, 7168][7168, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_2, mul_3);  sum_2 = mul_3 = None
        convert_element_type_2: "bf16[s32, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add, torch.bfloat16);  add = None
        return (convert_element_type_2,)
