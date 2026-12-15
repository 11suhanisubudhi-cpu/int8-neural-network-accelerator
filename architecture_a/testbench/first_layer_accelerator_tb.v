
`timescale 1ns/1ps

module first_layer_accelerator_tb;

    reg clk;
    reg rst;
    reg start;

    reg signed [7:0] input_memory [0:783];
    reg [31:0] expected_memory [0:63];

    wire signed [7:0] input_data;
    wire [9:0] input_address;

    wire result_valid;
    wire [5:0] result_neuron;
    wire signed [31:0] result_data;

    wire done;

    integer i;
    integer pass_count;
    integer fail_count;

    reg signed [31:0] expected_value;


    // Supply input pixel using the address from the controller
    assign input_data = input_memory[input_address];


    // Instantiate accelerator
    first_layer_accelerator DUT (

        .clk(clk),
        .rst(rst),
        .start(start),

        .input_data(input_data),
        .input_address(input_address),

        .result_valid(result_valid),
        .result_neuron(result_neuron),
        .result_data(result_data),

        .done(done)

    );


    // Clock generation
    always #5 clk = ~clk;


    initial begin

        $display("FIRST LAYER ACCELERATOR VERIFICATION");
        $display("====================================");

        // Load input and expected results
        $readmemh("shared/mem/input.mem", input_memory);
        $readmemh("shared/mem/expected_z1.mem", expected_memory);

        clk = 0;
        rst = 1;
        start = 0;

        pass_count = 0;
        fail_count = 0;

        // Reset accelerator
        #12;
        rst = 0;

        // Start processing
        @(negedge clk);
        start = 1;

        @(negedge clk);
        start = 0;


        // Collect all 64 neuron results
        for (i = 0; i < 64; i = i + 1) begin

            wait(result_valid == 1'b1);
            #1;

            expected_value = $signed(expected_memory[i]);

            $display(
                "Neuron %0d | Verilog: %0d | Python: %0d",
                result_neuron,
                result_data,
                expected_value
            );

            if ((result_neuron == i) &&
                (result_data == expected_value)) begin

                pass_count = pass_count + 1;

            end

            else begin

                fail_count = fail_count + 1;

            end

            wait(result_valid == 1'b0);

        end


        // Final verification
        $display("\n====================================");
        $display("TOTAL NEURONS: %0d", pass_count + fail_count);
        $display("PASSED: %0d", pass_count);
        $display("FAILED: %0d", fail_count);

        if (pass_count == 64 && fail_count == 0)
            $display("\nPASS: ALL 64 NEURONS MATCH PYTHON!");

        else
            $display("\nFAIL: SOME NEURON RESULTS DO NOT MATCH!");

        $display("====================================");

        $finish;

    end

endmodule

