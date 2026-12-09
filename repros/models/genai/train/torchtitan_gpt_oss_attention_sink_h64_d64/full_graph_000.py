class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[64][1]cuda:0", primals_2: "f32[16384, 64][64, 1]cuda:0", primals_3: "bf16[16384, 64, 64][4096, 64, 1]cuda:0"):
        # No stacktrace found for following nodes
        view: "f32[1, 64][64, 1]cuda:0" = torch.ops.aten.reshape.default(primals_1, [1, -1])
        sub: "f32[16384, 64][64, 1]cuda:0" = torch.ops.aten.sub.Tensor(primals_2, view);  view = None
        sigmoid: "f32[16384, 64][64, 1]cuda:0" = torch.ops.aten.sigmoid.default(sub);  sub = None
        unsqueeze: "f32[16384, 64, 1][64, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(sigmoid, -1);  sigmoid = None
        convert_element_type: "bf16[16384, 64, 1][64, 1, 1]cuda:0" = torch.ops.prims.convert_element_type.default(unsqueeze, torch.bfloat16);  unsqueeze = None
        mul: "bf16[16384, 64, 64][4096, 64, 1]cuda:0" = torch.ops.aten.mul.Tensor(primals_3, convert_element_type);  convert_element_type = None
        return (mul, primals_1, primals_2, primals_3)
