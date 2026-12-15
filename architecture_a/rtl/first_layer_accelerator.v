
module first_layer_accelerator (

    input wire clk,
    input wire rst,
    input wire start,

    input wire signed [7:0] input_data,

    output wire [9:0] input_address,

    output wire result_valid,
    output wire [5:0] result_neuron,

    output wire signed [31:0] result_data,
    output wire signed [7:0] activation_data,

    output wire done

);

    wire [15:0] weight_address;
    wire [5:0] bias_address;

    wire signed [7:0] weight_data;
    wire signed [31:0] bias_data;

    wire signed [31:0] accumulator;

    wire mac_clear;
    wire mac_enable;


    // First-layer weight and bias memory
    weight_memory MEM (

        .weight_address(weight_address),
        .bias_address(bias_address),

        .weight_data(weight_data),
        .bias_data(bias_data)

    );


    // Reusable MAC unit
    mac_unit MAC (

        .clk(clk),
        .rst(rst),

        .clear(mac_clear),
        .enable(mac_enable),

        .A(input_data),
        .B(weight_data),

        .accumulator(accumulator)

    );


    // First-layer controller
    first_layer_controller CTRL (

        .clk(clk),
        .rst(rst),
        .start(start),

        .input_data(input_data),
        .weight_data(weight_data),
        .bias_data(bias_data),
        .accumulator(accumulator),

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


    // ReLU and fixed-point INT8 quantization
    activation_quantizer ACT (

        .z1(result_data),
        .activation(activation_data)

    );


endmodule
