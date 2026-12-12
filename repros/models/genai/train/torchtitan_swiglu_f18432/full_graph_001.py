class GraphModule(torch.nn.Module):
    def forward(self, getitem: "bf16[16384, 18432][36864, 1]cuda:0", getitem_1: "bf16[16384, 18432][36864, 1]cuda:0", tangents_1: "bf16[16384, 18432][18432, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 18432][18432, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem, torch.float32);  getitem = None
        neg: "f32[16384, 18432][18432, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type)
        exp: "f32[16384, 18432][18432, 1]cuda:0" = torch.ops.aten.exp.default(neg);  neg = None
        add: "f32[16384, 18432][18432, 1]cuda:0" = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div: "f32[16384, 18432][18432, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type, add);  add = None
        convert_element_type_1: "bf16[16384, 18432][18432, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div, torch.bfloat16);  div = None
        mul_1: "bf16[16384, 18432][18432, 1]cuda:0" = torch.ops.aten.mul.Tensor(tangents_1, convert_element_type_1);  convert_element_type_1 = None
        mul_2: "bf16[16384, 18432][18432, 1]cuda:0" = torch.ops.aten.mul.Tensor(tangents_1, getitem_1);  tangents_1 = getitem_1 = None
        convert_element_type_2: "f32[16384, 18432][18432, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_2, torch.float32);  mul_2 = None
        sigmoid: "f32[16384, 18432][18432, 1]cuda:0" = torch.ops.aten.sigmoid.default(convert_element_type)
        mul_3: "f32[16384, 18432][18432, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_2, sigmoid);  convert_element_type_2 = None
        sub: "f32[16384, 18432][18432, 1]cuda:0" = torch.ops.aten.sub.Tensor(1, sigmoid);  sigmoid = None
        mul_4: "f32[16384, 18432][18432, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, sub);  convert_element_type = sub = None
        add_1: "f32[16384, 18432][18432, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_4, 1);  mul_4 = None
        mul_5: "f32[16384, 18432][18432, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_3, add_1);  mul_3 = add_1 = None
        convert_element_type_4: "bf16[16384, 18432][18432, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_5, torch.bfloat16);  mul_5 = None
        cat: "bf16[16384, 36864][36864, 1]cuda:0" = torch.ops.aten.cat.default([convert_element_type_4, mul_1], 1);  convert_element_type_4 = mul_1 = None
        view: "bf16[16384, 2, 18432][36864, 18432, 1]cuda:0" = torch.ops.aten.reshape.default(cat, [16384, 2, 18432]);  cat = None
        return (view,)
