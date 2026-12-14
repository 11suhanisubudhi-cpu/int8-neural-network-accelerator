
module mnist_accelerator_tb;

    reg clk;
    reg rst;
    reg start;

    reg signed [7:0] pixel_memory [0:783];

    wire signed [7:0] pixel_data;
    wire [9:0] pixel_address;

    wire result_valid;
    wire [3:0] result_neuron;
    wire signed [31:0] result_data;

    wire done;

    reg signed [31:0] expected_z2 [0:9];

    integer i;
    integer passed;
    integer failed;

    reg [3:0] predicted_digit;

    assign pixel_data = pixel_memory[pixel_address];

    // Complete MNIST accelerator
    mnist_accelerator DUT (
        .clk(clk),
        .rst(rst),
        .start(start),

        .pixel_data(pixel_data),
        .pixel_address(pixel_address),

        .result_valid(result_valid),
        .result_neuron(result_neuron),
        .result_data(result_data),

        .done(done)
    );

    // 10 ns clock
    always #5 clk = ~clk;

    initial begin

        clk = 0;
        rst = 1;
        start = 0;

        passed = 0;
        failed = 0;
        predicted_digit = 0;

        // Load MNIST input image
        $readmemh("mem/input.mem", pixel_memory);

        // Load expected Python logits
        $readmemh("mem/expected_z2.mem", expected_z2);

        $display("COMPLETE MNIST ACCELERATOR VERIFICATION");
        $display("=======================================");

        // Reset
        #20;
        rst = 0;

        // Start complete accelerator
        @(negedge clk);
        start = 1;

        @(negedge clk);
        start = 0;

        // Check all 10 final output logits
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

            wait(result_valid == 1'b0);

        end

        // Wait until the complete accelerator finishes
        wait(done == 1'b1);

        // Determine predicted digit from Python reference
        for (i = 1; i < 10; i = i + 1) begin
            if (expected_z2[i] > expected_z2[predicted_digit])
                predicted_digit = i;
        end

        $display("=======================================");
        $display("TOTAL: %0d", passed + failed);
        $display("PASSED: %0d", passed);
        $display("FAILED: %0d", failed);
        $display("Predicted digit: %0d", predicted_digit);

        if (passed == 10 && predicted_digit == 7)
            $display("PASS: COMPLETE MNIST ACCELERATOR VERIFIED!");
        else
            $display("FAIL: COMPLETE ACCELERATOR CHECK FAILED!");

        $finish;

    end

endmodule
