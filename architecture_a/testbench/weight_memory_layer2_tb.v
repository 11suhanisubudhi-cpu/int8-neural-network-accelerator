
`timescale 1ns/1ps

module weight_memory_layer2_tb;

    reg [9:0] weight_address;
    reg [3:0] bias_address;

    wire signed [7:0] weight_data;
    wire signed [31:0] bias_data;


    weight_memory_layer2 DUT (

        .weight_address(weight_address),
        .bias_address(bias_address),

        .weight_data(weight_data),
        .bias_data(bias_data)

    );


    initial begin

        $display("SECOND LAYER MEMORY VERIFICATION");
        $display("================================");

        #10;

        weight_address = 0;
        bias_address = 0;

        #10;

        $display("Weight address 0: %0d", weight_data);
        $display("Bias address 0: %0d", bias_data);


        weight_address = 1;
        bias_address = 1;

        #10;

        $display("Weight address 1: %0d", weight_data);
        $display("Bias address 1: %0d", bias_data);


        // First weight of output neuron 1.
        weight_address = 64;
        bias_address = 2;

        #10;

        $display("Weight address 64: %0d", weight_data);
        $display("Bias address 2: %0d", bias_data);


        $display("================================");
        $display("SECOND LAYER MEMORY TEST COMPLETE");

        $finish;

    end

endmodule

