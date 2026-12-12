class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[4096, 7168][7168, 1]cuda:0", tangents_1: "bf16[4096, 128][128, 1]cuda:0", tangents_2: "bf16[4096, 32][32, 1]cuda:0"):
        # No stacktrace found for following nodes
        permute_2: "bf16[32, 4096][1, 32]cuda:0" = torch.ops.aten.permute.default(tangents_2, [1, 0]);  tangents_2 = None
        mm_2: "bf16[32, 7168][7168, 1]cuda:0" = torch.ops.aten.mm.default(permute_2, primals_1);  permute_2 = None
        permute_5: "bf16[128, 4096][1, 128]cuda:0" = torch.ops.aten.permute.default(tangents_1, [1, 0]);  tangents_1 = None
        mm_3: "bf16[128, 7168][7168, 1]cuda:0" = torch.ops.aten.mm.default(permute_5, primals_1);  permute_5 = primals_1 = None
        return (None, mm_3, mm_2)
