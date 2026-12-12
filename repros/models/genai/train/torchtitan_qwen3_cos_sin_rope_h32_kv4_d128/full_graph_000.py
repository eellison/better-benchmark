class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[16384, 1, 256][256, 256, 1]cuda:0", primals_2: "bf16[16384, 32, 128][4096, 128, 1]cuda:0", primals_3: "bf16[16384, 4, 128][512, 128, 1]cuda:0"):
        # No stacktrace found for following nodes
        split = torch.ops.aten.split.Tensor(primals_1, 128, -1)
        getitem: "f32[16384, 1, 128][256, 256, 1]cuda:0" = split[0]
        getitem_1: "f32[16384, 1, 128][256, 256, 1]cuda:0" = split[1];  split = None
        convert_element_type: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_2, torch.float32);  primals_2 = None
        mul: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, getitem)
        split_1 = torch.ops.aten.split.Tensor(convert_element_type, 64, -1);  convert_element_type = None
        getitem_2: "f32[16384, 32, 64][4096, 128, 1]cuda:0" = split_1[0]
        getitem_3: "f32[16384, 32, 64][4096, 128, 1]cuda:0" = split_1[1];  split_1 = None
        neg: "f32[16384, 32, 64][2048, 64, 1]cuda:0" = torch.ops.aten.neg.default(getitem_3);  getitem_3 = None
        cat: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.cat.default([neg, getitem_2], -1);  neg = getitem_2 = None
        mul_1: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(cat, getitem_1);  cat = None
        add: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.add.Tensor(mul, mul_1);  mul = mul_1 = None
        convert_element_type_2: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_3, torch.float32);  primals_3 = None
        mul_2: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_2, getitem);  getitem = None
        split_2 = torch.ops.aten.split.Tensor(convert_element_type_2, 64, -1);  convert_element_type_2 = None
        getitem_4: "f32[16384, 4, 64][512, 128, 1]cuda:0" = split_2[0]
        getitem_5: "f32[16384, 4, 64][512, 128, 1]cuda:0" = split_2[1];  split_2 = None
        neg_1: "f32[16384, 4, 64][256, 64, 1]cuda:0" = torch.ops.aten.neg.default(getitem_5);  getitem_5 = None
        cat_1: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.cat.default([neg_1, getitem_4], -1);  neg_1 = getitem_4 = None
        mul_3: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(cat_1, getitem_1);  cat_1 = getitem_1 = None
        add_1: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_2, mul_3);  mul_2 = mul_3 = None
        convert_element_type_4: "bf16[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add, torch.bfloat16);  add = None
        convert_element_type_5: "bf16[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16);  add_1 = None
        return (convert_element_type_4, convert_element_type_5, primals_1)
