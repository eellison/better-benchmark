class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[2048, 10240][10240, 1]cuda:0", primals_2: "bf16[320, 10240][10240, 1]cuda:0", primals_3: "bf16[4, 10240][10240, 1]cuda:0"):
        # No stacktrace found for following nodes
        permute: "bf16[10240, 320][1, 10240]cuda:0" = torch.ops.aten.permute.default(primals_2, [1, 0]);  primals_2 = None
        mm: "bf16[2048, 320][320, 1]cuda:0" = torch.ops.aten.mm.default(primals_1, permute)
        permute_1: "bf16[10240, 4][1, 10240]cuda:0" = torch.ops.aten.permute.default(primals_3, [1, 0]);  primals_3 = None
        mm_1: "bf16[2048, 4][4, 1]cuda:0" = torch.ops.aten.mm.default(primals_1, permute_1)
        permute_4: "bf16[4, 10240][10240, 1]cuda:0" = torch.ops.aten.permute.default(permute_1, [1, 0]);  permute_1 = None
        permute_8: "bf16[320, 10240][10240, 1]cuda:0" = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        return (mm, mm_1, primals_1, permute_4, permute_8)
