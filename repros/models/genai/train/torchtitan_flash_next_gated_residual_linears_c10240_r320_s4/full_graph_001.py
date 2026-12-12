class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[2048, 10240][10240, 1]cuda:0", permute_4: "bf16[4, 10240][10240, 1]cuda:0", permute_8: "bf16[320, 10240][10240, 1]cuda:0", tangents_1: "bf16[2048, 320][320, 1]cuda:0", tangents_2: "bf16[2048, 4][4, 1]cuda:0"):
        # No stacktrace found for following nodes
        permute_2: "bf16[4, 2048][1, 4]cuda:0" = torch.ops.aten.permute.default(tangents_2, [1, 0])
        mm_2: "bf16[4, 10240][10240, 1]cuda:0" = torch.ops.aten.mm.default(permute_2, primals_1);  permute_2 = None
        mm_3: "bf16[2048, 10240][10240, 1]cuda:0" = torch.ops.aten.mm.default(tangents_2, permute_4);  tangents_2 = permute_4 = None
        permute_6: "bf16[320, 2048][1, 320]cuda:0" = torch.ops.aten.permute.default(tangents_1, [1, 0])
        mm_4: "bf16[320, 10240][10240, 1]cuda:0" = torch.ops.aten.mm.default(permute_6, primals_1);  permute_6 = primals_1 = None
        mm_5: "bf16[2048, 10240][10240, 1]cuda:0" = torch.ops.aten.mm.default(tangents_1, permute_8);  tangents_1 = permute_8 = None
        add: "bf16[2048, 10240][10240, 1]cuda:0" = torch.ops.aten.add.Tensor(mm_3, mm_5);  mm_3 = mm_5 = None
        return (add, mm_4, mm_2)
