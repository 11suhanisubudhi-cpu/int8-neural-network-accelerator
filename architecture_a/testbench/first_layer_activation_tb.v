
module first_layer_activation_tb;

    reg clk;
    reg rst;
    reg start;

    wire signed [7:0] input_data;
    wire [9:0] input_address;

    wire result_valid;
    wire [5:0] result_neuron;
    wire signed [31:0] result_data;
    wire signed [7:0] activation_data;
    wire done;

    reg signed [7:0] input_memory [0:783];
    reg [7:0] expected_activation [0:63];

    integer i;
    integer passed;
    integer failed;

    assign input_data = input_memory[input_address];

    first_layer_accelerator DUT (
        .clk(clk),
        .rst(rst),
        .start(start),
        .input_data(input_data),
        .input_address(input_address),
        .result_valid(result_valid),
        .result_neuron(result_neuron),
        .result_data(result_data),
        .activation_data(activation_data),
        .done(done)
    );

    // 10 ns clock period
    always #5 clk = ~clk;

    initial begin

        clk = 0;
        rst = 1;
        start = 0;
        passed = 0;
        failed = 0;

        $readmemh("shared/mem/input.mem", input_memory);
        $readmemh("shared/mem/expected_activations.mem", expected_activation);

        $display("FIRST LAYER ACTIVATION VERIFICATION");
        $display("===================================");

        #20;
        rst = 0;

        @(negedge clk);
        start = 1;

        @(negedge clk);
        start = 0;

        // Check all 64 hidden-neuron activations
        for (i = 0; i < 64; i = i + 1) begin

            wait(result_valid == 1'b1);
            #1;

            if (result_neuron == i &&
                activation_data == expected_activation[i]) begin

                passed = passed + 1;

                $display(
                    "Neuron %0d | Z1: %0d | Activation: %0d | PASS",
                    result_neuron,
                    result_data,
                    activation_data
                );

            end
            else begin

                failed = failed + 1;

                $display(
                    "Neuron %0d | Expected: %0d | Actual: %0d | FAIL",
                    i,
                    expected_activation[i],
                    activation_data
                );

            end

            wait(result_valid == 1'b0);

        end

        $display("===================================");
        $display("TOTAL: %0d", passed + failed);
        $display("PASSED: %0d", passed);
        $display("FAILED: %0d", failed);

        if (failed == 0)
            $display("PASS: ALL 64 FIRST-LAYER ACTIVATIONS MATCH PYTHON!");
        else
            $display("FAIL: ACTIVATION MISMATCH DETECTED!");

        $finish;

    end

endmodule

