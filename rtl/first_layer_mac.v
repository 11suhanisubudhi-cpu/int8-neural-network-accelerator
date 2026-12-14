
module first_layer_mac (
    input wire clk,
    input wire rst,
    input wire clear,
    input wire enable,

    input wire [15:0] weight_address,
    input wire [5:0] bias_address,

    input wire signed [7:0] input_data,

    output wire signed [7:0] weight_data,
    output wire signed [31:0] bias_data,
    output wire signed [31:0] accumulator
);

    weight_memory MEM (
        .weight_address(weight_address),
        .bias_address(bias_address),
        .weight_data(weight_data),
        .bias_data(bias_data)
    );

    mac_unit MAC (
        .clk(clk),
        .rst(rst),
        .clear(clear),
        .enable(enable),
        .A(input_data),
        .B(weight_data),
        .accumulator(accumulator)
    );

endmodule
