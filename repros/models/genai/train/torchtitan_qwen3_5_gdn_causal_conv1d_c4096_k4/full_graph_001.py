class GraphModule(torch.nn.Module):
    def forward(self, primals_2: "bf16[4096, 1, 4][4, 4, 1]cuda:0", constant_pad_nd: "bf16[1, 4096, 8195][33566720, 8195, 1]cuda:0", tangents_1: "bf16[1, 4096, 8192][33554432, 8192, 1]cuda:0"):
        # No stacktrace found for following nodes
        convolution_backward = torch.ops.aten.convolution_backward.default(tangents_1, constant_pad_nd, primals_2, [0], [1], [0], [1], False, [0], 4096, [True, True, False]);  tangents_1 = constant_pad_nd = primals_2 = None
        getitem: "bf16[1, 4096, 8195][33566720, 8195, 1]cuda:0" = convolution_backward[0]
        getitem_1: "bf16[4096, 1, 4][4, 4, 1]cuda:0" = convolution_backward[1];  convolution_backward = None
        constant_pad_nd_1: "bf16[1, 4096, 8192][33554432, 8192, 1]cuda:0" = torch.ops.aten.constant_pad_nd.default(getitem, [-3, 0]);  getitem = None
        return (constant_pad_nd_1, getitem_1)
