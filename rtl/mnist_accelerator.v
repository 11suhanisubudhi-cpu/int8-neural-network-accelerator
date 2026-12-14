
module mnist_accelerator (
    input wire clk,
    input wire rst,
    input wire start,

    input wire signed [7:0] pixel_data,
    output wire [9:0] pixel_address,

    output wire result_valid,
    output wire [3:0] result_neuron,
    output wire signed [31:0] result_data,

    output wire done
);

    // First-layer signals
    wire first_result_valid;
    wire [5:0] first_result_neuron;
    wire signed [31:0] first_result_data;
    wire signed [7:0] first_activation_data;
    wire first_done;

    // Second-layer signals
    wire [5:0] second_input_address;
    wire signed [7:0] second_input_data;

    wire second_done;

    // Storage for 64 hidden-layer activations
    reg signed [7:0] activation_memory [0:63];

    // Store each first-layer activation
    always @(posedge clk) begin
        if (first_result_valid) begin
            activation_memory[first_result_neuron]
                <= first_activation_data;
        end
    end

    // Read stored activations for second layer
    assign second_input_data =
        activation_memory[second_input_address];

    // First-layer accelerator
    first_layer_accelerator FIRST_LAYER (
        .clk(clk),
        .rst(rst),
        .start(start),

        .input_data(pixel_data),
        .input_address(pixel_address),

        .result_valid(first_result_valid),
        .result_neuron(first_result_neuron),
        .result_data(first_result_data),
        .activation_data(first_activation_data),

        .done(first_done)
    );

    // Second-layer accelerator
    // Starts automatically after first layer finishes
    second_layer_accelerator SECOND_LAYER (
        .clk(clk),
        .rst(rst),
        .start(first_done),

        .input_data(second_input_data),
        .input_address(second_input_address),

        .result_valid(result_valid),
        .result_neuron(result_neuron),
        .result_data(result_data),

        .done(second_done)
    );

    assign done = second_done;

endmodule
