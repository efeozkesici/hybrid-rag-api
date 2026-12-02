# Running PyTorch models in the browser with ONNX and WebAssembly

To run a PyTorch model client-side, export it to ONNX with torch.onnx.export, choosing a fixed opset that the target runtime supports and marking the batch dimension as dynamic if needed. Validate the export by comparing ONNX Runtime outputs against the PyTorch outputs on a few real inputs.

Latency work happens next. Constant folding and operator fusion shrink the graph, and post-training quantization to int8 reduces both download size and inference time at a small accuracy cost, so re-check accuracy on a held-out set after quantizing.

In the browser, ONNX Runtime Web can execute the model through a WebAssembly backend. Enable SIMD and, where the page is cross-origin isolated, multi-threading to speed it up. For real-time video such as face tracking, keep pre- and post-processing in the same WASM module to avoid copying frames between JavaScript and WASM memory.
