
module second_layer_accelerator_tb;

    reg clk;
    reg rst;
    reg start;

    wire signed [7:0] input_data;
    wire [5:0] input_address;

    wire result_valid;
    wire [3:0] result_neuron;
    wire signed [31:0] result_data;

    wire done;

    reg signed [7:0] activation_memory [0:63];
    reg signed [31:0] expected_z2 [0:9];

    integer i;
    integer passed;
    integer failed;

    reg [3:0] predicted_digit;

    assign input_data = activation_memory[input_address];

    // Device under test
    second_layer_accelerator DUT (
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

    // Clock: 10 ns period
    always #5 clk = ~clk;

    initial begin

        clk = 0;
        rst = 1;
        start = 0;

        passed = 0;
        failed = 0;
        predicted_digit = 0;

        // Load first-layer activations
        $readmemh("shared/mem/expected_activations.mem",
                  activation_memory);

        // Load Python reference logits
        $readmemh("shared/mem/expected_z2.mem",
                  expected_z2);

        $display("SECOND LAYER ACCELERATOR VERIFICATION");
        $display("=====================================");

        // Reset
        #20;
        rst = 0;

        // Start computation
        @(negedge clk);
        start = 1;

        @(negedge clk);
        start = 0;

        // Check all 10 output neurons
        for (i = 0; i < 10; i = i + 1) begin

            wait(result_valid == 1'b1);
            #1;

            $display(
                "Digit %0d | Verilog: %0d | Python: %0d",
                result_neuron,
                result_data,
                expected_z2[i]
            );

            if ((result_neuron == i) &&
                (result_data == expected_z2[i])) begin

                passed = passed + 1;
                $display("PASS");

            end
            else begin

                failed = failed + 1;
                $display("FAIL");

            end

            // Wait for result_valid to go low
            wait(result_valid == 1'b0);

        end

        // Determine predicted digit
        for (i = 1; i < 10; i = i + 1) begin
            if (expected_z2[i] > expected_z2[predicted_digit])
                predicted_digit = i;
        end

        $display("=====================================");
        $display("TOTAL: %0d", passed + failed);
        $display("PASSED: %0d", passed);
        $display("FAILED: %0d", failed);
        $display("Python predicted digit: %0d", predicted_digit);

        if (passed == 10 && predicted_digit == 7)
            $display("PASS: SECOND LAYER VERIFIED!");
        else
            $display("FAIL: CHECK SECOND LAYER!");

        wait(done == 1'b1);

        $finish;

    end

endmodule

