class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[16384, 4][4, 1]cuda:0", primals_2: "bf16[16384, 4096][4096, 1]cuda:0", primals_3: "f32[16384, 4, 4][16, 4, 1]cuda:0", primals_4: "bf16[16384, 4, 4096][16384, 4096, 1]cuda:0", tangents_1: "bf16[16384, 4, 4096][16384, 4096, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type_1: "f32[16384, 4, 4096][16384, 4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_1, torch.float32);  tangents_1 = None
        unsqueeze_4: "f32[16384, 1, 4, 4096][16384, 16384, 4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(convert_element_type_1, 1)
        expand: "f32[16384, 4, 4, 4096][16384, 0, 4096, 1]cuda:0" = torch.ops.aten.expand.default(unsqueeze_4, [16384, 4, 4, 4096]);  unsqueeze_4 = None
        unsqueeze_2: "f32[16384, 4, 4, 1][16, 4, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(primals_3, -1);  primals_3 = None
        mul_2: "f32[16384, 4, 4, 4096][65536, 16384, 4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(expand, unsqueeze_2);  unsqueeze_2 = None
        unsqueeze_3: "bf16[16384, 4, 1, 4096][16384, 4096, 4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(primals_4, -2);  primals_4 = None
        mul_3: "f32[16384, 4, 4, 4096][65536, 16384, 4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(expand, unsqueeze_3);  expand = unsqueeze_3 = None
        sum_2: "f32[16384, 4, 4, 1][16, 4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_3, [3], True);  mul_3 = None
        sum_3: "f32[16384, 4, 1, 4096][16384, 4096, 4096, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_2, [2], True);  mul_2 = None
        convert_element_type_2: "bf16[16384, 4, 1, 4096][16384, 4096, 4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(sum_3, torch.bfloat16);  sum_3 = None
        squeeze: "bf16[16384, 4, 4096][16384, 4096, 1]cuda:0" = torch.ops.aten.squeeze.dim(convert_element_type_2, -2);  convert_element_type_2 = None
        squeeze_1: "f32[16384, 4, 4][16, 4, 1]cuda:0" = torch.ops.aten.squeeze.dim(sum_2, -1);  sum_2 = None
        unsqueeze: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(primals_1, -1);  primals_1 = None
        mul_4: "f32[16384, 4, 4096][16384, 4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_1, unsqueeze);  unsqueeze = None
        unsqueeze_1: "bf16[16384, 1, 4096][4096, 4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(primals_2, -2);  primals_2 = None
        mul_5: "f32[16384, 4, 4096][16384, 4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_1, unsqueeze_1);  convert_element_type_1 = unsqueeze_1 = None
        sum_4: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_5, [2], True);  mul_5 = None
        sum_5: "f32[16384, 1, 4096][4096, 4096, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_4, [1], True);  mul_4 = None
        convert_element_type_3: "bf16[16384, 1, 4096][4096, 4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(sum_5, torch.bfloat16);  sum_5 = None
        squeeze_2: "bf16[16384, 4096][4096, 1]cuda:0" = torch.ops.aten.squeeze.dim(convert_element_type_3, -2);  convert_element_type_3 = None
        squeeze_3: "f32[16384, 4][4, 1]cuda:0" = torch.ops.aten.squeeze.dim(sum_4, -1);  sum_4 = None
        return (squeeze_3, squeeze_2, squeeze_1, squeeze)
