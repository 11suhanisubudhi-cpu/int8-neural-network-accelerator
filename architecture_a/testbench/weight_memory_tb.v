
`timescale 1ns/1ps

module weight_memory_tb;

    reg [15:0] weight_address;
    reg [5:0] bias_address;

    wire signed [7:0] weight_data;
    wire signed [31:0] bias_data;


    // Instantiate memory module.
    weight_memory DUT (

        .weight_address(weight_address),
        .bias_address(bias_address),

        .weight_data(weight_data),
        .bias_data(bias_data)

    );


    initial begin

        $display("WEIGHT MEMORY VERIFICATION");
        $display("==========================");

        // Allow memory files to load.
        #10;

        // Test first weight and first bias.
        weight_address = 0;
        bias_address = 0;

        #10;

        $display(
            "Weight address 0: %0d",
            weight_data
        );

        $display(
            "Bias address 0: %0d",
            bias_data
        );


        // Test another weight.
        weight_address = 1;
        bias_address = 1;

        #10;

        $display(
            "Weight address 1: %0d",
            weight_data
        );

        $display(
            "Bias address 1: %0d",
            bias_data
        );


        // Test the first weight of neuron 1.
        weight_address = 784;
        bias_address = 2;

        #10;

        $display(
            "Weight address 784: %0d",
            weight_data
        );

        $display(
            "Bias address 2: %0d",
            bias_data
        );


        $display("==========================");
        $display("MEMORY TEST COMPLETE");

        $finish;

    end

endmodule

