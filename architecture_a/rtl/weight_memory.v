
module weight_memory (

    input wire [15:0] weight_address,
    input wire [5:0] bias_address,

    output reg signed [7:0] weight_data,
    output reg signed [31:0] bias_data

);

    // First layer contains 64 x 784 weights.
    reg signed [7:0] weights [0:50175];

    // First layer contains 64 biases.
    reg signed [31:0] biases [0:63];


    // Load trained parameters from memory files.
    initial begin

        $readmemh("shared/mem/weights1.mem", weights);

        $readmemh("shared/mem/biases1.mem", biases);

    end


    // Read selected weight and bias.
    always @(*) begin

        weight_data = weights[weight_address];

        bias_data = biases[bias_address];

    end

endmodule
