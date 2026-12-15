
`timescale 1ns/1ps

module first_layer_mac_tb;

    reg clk;
    reg rst;
    reg clear;
    reg enable;

    reg [15:0] weight_address;
    reg [5:0] bias_address;

    reg signed [7:0] input_data;

    wire signed [7:0] weight_data;
    wire signed [31:0] bias_data;
    wire signed [31:0] accumulator;

    reg signed [7:0] input_memory [0:783];
    reg [31:0] expected_memory [0:0];

    reg signed [31:0] actual_z1;

    integer i;

    first_layer_mac DUT (
        .clk(clk),
        .rst(rst),
        .clear(clear),
        .enable(enable),
        .weight_address(weight_address),
        .bias_address(bias_address),
        .input_data(input_data),
        .weight_data(weight_data),
        .bias_data(bias_data),
        .accumulator(accumulator)
    );

    always #5 clk = ~clk;

    initial begin

        $display("FIRST LAYER NEURON VERIFICATION");
        $display("================================");

        $readmemh("shared/mem/input.mem", input_memory);
        $readmemh("shared/mem/expected_z1.mem", expected_memory);

        clk = 0;
        rst = 1;
        clear = 0;
        enable = 0;

        weight_address = 0;
        bias_address = 0;
        input_data = 0;

        #12;
        rst = 0;
        clear = 1;

        @(posedge clk);
        #1;

        clear = 0;
        enable = 1;

        for (i = 0; i < 784; i = i + 1) begin

            weight_address = i;
            input_data = input_memory[i];

            @(posedge clk);
            #1;

        end

        enable = 0;

        actual_z1 = accumulator + bias_data;

        $display("\nInput pixels processed: %0d", i);
        $display("MAC accumulator: %0d", accumulator);
        $display("Neuron bias: %0d", bias_data);

        $display("Verilog Z1 result: %0d", actual_z1);

        $display("Python expected Z1: %0d",
                 $signed(expected_memory[0]));

        if (actual_z1 == $signed(expected_memory[0]))
            $display("\nPASS: First neuron calculation matches Python!");
        else
            $display("\nFAIL: First neuron calculation does not match!");

        $display("================================");

        $finish;

    end

endmodule

