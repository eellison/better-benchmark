class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[4096, 7168][7168, 1]cuda:0", primals_2: "bf16[128, 7168][7168, 1]cuda:0", primals_3: "bf16[32, 7168][7168, 1]cuda:0"):
        # No stacktrace found for following nodes
        permute: "bf16[7168, 128][1, 7168]cuda:0" = torch.ops.aten.permute.default(primals_2, [1, 0]);  primals_2 = None
        mm: "bf16[4096, 128][128, 1]cuda:0" = torch.ops.aten.mm.default(primals_1, permute);  permute = None
        permute_1: "bf16[7168, 32][1, 7168]cuda:0" = torch.ops.aten.permute.default(primals_3, [1, 0]);  primals_3 = None
        mm_1: "bf16[4096, 32][32, 1]cuda:0" = torch.ops.aten.mm.default(primals_1, permute_1);  permute_1 = None
        return (mm, mm_1, primals_1)
