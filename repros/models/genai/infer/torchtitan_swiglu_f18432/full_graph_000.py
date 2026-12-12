class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "bf16[16384, 2, 18432][36864, 18432, 1]cuda:0"):
        # No stacktrace found for following nodes
        unbind = torch.ops.aten.unbind.int(arg0_1, -2);  arg0_1 = None
        getitem: "bf16[16384, 18432][36864, 1]cuda:0" = unbind[0]
        getitem_1: "bf16[16384, 18432][36864, 1]cuda:0" = unbind[1];  unbind = None
        convert_element_type: "f32[16384, 18432][18432, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem, torch.float32);  getitem = None
        neg: "f32[16384, 18432][18432, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type)
        exp: "f32[16384, 18432][18432, 1]cuda:0" = torch.ops.aten.exp.default(neg);  neg = None
        add: "f32[16384, 18432][18432, 1]cuda:0" = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div: "f32[16384, 18432][18432, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type, add);  convert_element_type = add = None
        convert_element_type_1: "bf16[16384, 18432][18432, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div, torch.bfloat16);  div = None
        mul: "bf16[16384, 18432][18432, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_1, getitem_1);  convert_element_type_1 = getitem_1 = None
        return (mul,)
