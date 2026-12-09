class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 128, 192][24576, 192, 1]cuda:0", primals_2: "bf16[16384, 64][64, 1]cuda:0", primals_3: "f32[16384, 1, 32][32, 32, 1]cuda:0", primals_4: "f32[16384, 1, 32][32, 32, 1]cuda:0"):
        # No stacktrace found for following nodes
        split_with_sizes = torch.ops.aten.split_with_sizes.default(primals_1, [128, 64], -1);  primals_1 = None
        getitem: "bf16[16384, 128, 128][24576, 192, 1]cuda:0" = split_with_sizes[0]
        getitem_1: "bf16[16384, 128, 64][24576, 192, 1]cuda:0" = split_with_sizes[1];  split_with_sizes = None
        convert_element_type: "f32[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_1, torch.float32);  getitem_1 = None
        view: "f32[16384, 128, 32, 2][8192, 64, 2, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type, [16384, 128, 32, 2]);  convert_element_type = None
        unbind = torch.ops.aten.unbind.int(view, -1);  view = None
        getitem_2: "f32[16384, 128, 32][8192, 64, 2]cuda:0" = unbind[0]
        getitem_3: "f32[16384, 128, 32][8192, 64, 2]cuda:0" = unbind[1];  unbind = None
        mul: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_2, primals_3)
        mul_1: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_3, primals_4)
        sub: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul, mul_1);  mul = mul_1 = None
        mul_2: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_2, primals_4);  getitem_2 = None
        mul_3: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_3, primals_3);  getitem_3 = None
        add: "f32[16384, 128, 32][4096, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_2, mul_3);  mul_2 = mul_3 = None
        unsqueeze: "f32[16384, 128, 32, 1][4096, 32, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(sub, 3);  sub = None
        unsqueeze_1: "f32[16384, 128, 32, 1][4096, 32, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add, 3);  add = None
        cat: "f32[16384, 128, 32, 2][8192, 64, 2, 1]cuda:0" = torch.ops.aten.cat.default([unsqueeze, unsqueeze_1], -1);  unsqueeze = unsqueeze_1 = None
        view_1: "f32[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.aten.reshape.default(cat, [16384, 128, 64]);  cat = None
        convert_element_type_1: "bf16[16384, 128, 64][8192, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_1, torch.bfloat16);  view_1 = None
        cat_1: "bf16[16384, 128, 192][24576, 192, 1]cuda:0" = torch.ops.aten.cat.default([getitem, convert_element_type_1], -1);  getitem = convert_element_type_1 = None
        unsqueeze_2: "bf16[16384, 1, 64][64, 64, 1]cuda:0" = torch.ops.aten.unsqueeze.default(primals_2, 1);  primals_2 = None
        convert_element_type_2: "f32[16384, 1, 64][64, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(unsqueeze_2, torch.float32);  unsqueeze_2 = None
        view_2: "f32[16384, 1, 32, 2][64, 64, 2, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_2, [16384, 1, 32, 2]);  convert_element_type_2 = None
        unbind_1 = torch.ops.aten.unbind.int(view_2, -1);  view_2 = None
        getitem_4: "f32[16384, 1, 32][64, 64, 2]cuda:0" = unbind_1[0]
        getitem_5: "f32[16384, 1, 32][64, 64, 2]cuda:0" = unbind_1[1];  unbind_1 = None
        mul_4: "f32[16384, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_4, primals_3)
        mul_5: "f32[16384, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_5, primals_4)
        sub_1: "f32[16384, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_4, mul_5);  mul_4 = mul_5 = None
        mul_6: "f32[16384, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_4, primals_4);  getitem_4 = None
        mul_7: "f32[16384, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(getitem_5, primals_3);  getitem_5 = None
        add_1: "f32[16384, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_6, mul_7);  mul_6 = mul_7 = None
        unsqueeze_3: "f32[16384, 1, 32, 1][32, 32, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(sub_1, 3);  sub_1 = None
        unsqueeze_4: "f32[16384, 1, 32, 1][32, 32, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add_1, 3);  add_1 = None
        cat_2: "f32[16384, 1, 32, 2][64, 64, 2, 1]cuda:0" = torch.ops.aten.cat.default([unsqueeze_3, unsqueeze_4], -1);  unsqueeze_3 = unsqueeze_4 = None
        view_3: "f32[16384, 1, 64][64, 64, 1]cuda:0" = torch.ops.aten.reshape.default(cat_2, [16384, 1, 64]);  cat_2 = None
        convert_element_type_3: "bf16[16384, 1, 64][64, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_3, torch.bfloat16);  view_3 = None
        return (cat_1, convert_element_type_3, primals_3, primals_4)
