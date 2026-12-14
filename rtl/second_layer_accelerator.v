
module second_layer_accelerator (
    input wire clk,
    input wire rst,
    input wire start,

    input wire signed [7:0] input_data,
    output wire [5:0] input_address,

    output wire result_valid,
    output wire [3:0] result_neuron,
    output wire signed [31:0] result_data,

    output wire done
);

    wire [9:0] weight_address;
    wire [3:0] bias_address;

    wire signed [7:0] weight_data;
    wire signed [31:0] bias_data;

    wire signed [31:0] accumulator;

    wire mac_clear;
    wire mac_enable;

    // Second-layer weight and bias memory
    weight_memory_layer2 MEM (
        .weight_address(weight_address),
        .bias_address(bias_address),
        .weight_data(weight_data),
        .bias_data(bias_data)
    );

    // Reusable multiply-accumulate unit
    mac_unit MAC (
        .clk(clk),
        .rst(rst),
        .clear(mac_clear),
        .enable(mac_enable),
        .A(input_data),
        .B(weight_data),
        .accumulator(accumulator)
    );

    // Second-layer controller
    second_layer_controller CTRL (
        .clk(clk),
        .rst(rst),
        .start(start),

        .accumulator(accumulator),
        .bias_data(bias_data),

        .input_address(input_address),
        .weight_address(weight_address),
        .bias_address(bias_address),

        .mac_clear(mac_clear),
        .mac_enable(mac_enable),

        .result_valid(result_valid),
        .result_neuron(result_neuron),
        .result_data(result_data),

        .done(done)
    );

endmodule
