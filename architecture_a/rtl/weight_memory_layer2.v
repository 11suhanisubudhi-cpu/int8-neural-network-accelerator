
module weight_memory_layer2 (

    input wire [9:0] weight_address,
    input wire [3:0] bias_address,

    output reg signed [7:0] weight_data,
    output reg signed [31:0] bias_data

);

    // Second layer: 10 neurons x 64 weights.
    reg signed [7:0] weights [0:639];

    // 10 output biases.
    reg signed [31:0] biases [0:9];


    initial begin

        $readmemh("shared/mem/weights2.mem", weights);

        $readmemh("shared/mem/biases2.mem", biases);

    end


    always @(*) begin

        weight_data = weights[weight_address];

        bias_data = biases[bias_address];

    end

endmodule
