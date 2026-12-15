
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

    integer image_index;
    integer i;
    integer j;
    integer passed;
    integer failed;
    integer prediction_passed;
    integer prediction_failed;
    integer python_prediction;

    reg [3:0] predicted_digit;
    reg signed [31:0] max_logit;

    reg [8*128-1:0] input_filename;
    reg [8*128-1:0] expected_filename;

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
        prediction_passed = 0;
        prediction_failed = 0;

        $display("MULTI-IMAGE MNIST ACCELERATOR VERIFICATION");
        $display("==========================================");

        // Test 10 images sequentially
        for (image_index = 0; image_index < 10;
             image_index = image_index + 1) begin

            // Reset accelerator before each image
            start = 0;
            rst = 1;
            #20;

            // Generate filenames
            $sformat(input_filename,
                     "shared/mem/input_%0d.mem", image_index);

            $sformat(expected_filename,
                     "shared/mem/expected_z2_%0d.mem", image_index);

            // Load this image and its Python reference
            $readmemh(input_filename, pixel_memory);
            $readmemh(expected_filename, expected_z2);

            // Calculate Python reference prediction
            python_prediction = 0;

            for (i = 1; i < 10; i = i + 1) begin
                if (expected_z2[i] >
                    expected_z2[python_prediction])
                    python_prediction = i;
            end

            // Initialize Verilog prediction tracking
            predicted_digit = 0;
            max_logit = -32'sd2147483647;

            $display("");
            $display("IMAGE %0d", image_index);
            $display("------------------------------------------");

            // Release reset and start inference
            @(negedge clk);
            rst = 0;

            @(negedge clk);
            start = 1;

            @(negedge clk);
            start = 0;

            // Collect and verify all 10 output logits
            for (j = 0; j < 10; j = j + 1) begin

                wait(result_valid == 1'b1);
                #1;

                $display(
                    "Digit %0d | Verilog: %0d | Python: %0d",
                    result_neuron,
                    result_data,
                    expected_z2[j]
                );

                if ((result_neuron == j) &&
                    (result_data == expected_z2[j])) begin

                    passed = passed + 1;
                    $display("PASS");

                end
                else begin

                    failed = failed + 1;
                    $display("FAIL");

                end

                // Calculate prediction from actual Verilog output
                if (result_data > max_logit) begin
                    max_logit = result_data;
                    predicted_digit = result_neuron;
                end

                wait(result_valid == 1'b0);

            end

            // Wait for inference to finish
            wait(done == 1'b1);

            $display("------------------------------------------");
            $display("Python prediction: %0d", python_prediction);
            $display("Verilog prediction: %0d", predicted_digit);

            if (predicted_digit == python_prediction) begin
                prediction_passed = prediction_passed + 1;
                $display("PREDICTION MATCH");
            end
            else begin
                prediction_failed = prediction_failed + 1;
                $display("PREDICTION MISMATCH");
            end

        end

        // Final verification summary
        $display("");
        $display("==========================================");
        $display("FINAL MNIST ACCELERATOR VERIFICATION");
        $display("==========================================");

        $display("Total logit comparisons: %0d", passed + failed);
        $display("Logits passed: %0d", passed);
        $display("Logits failed: %0d", failed);

        $display("------------------------------------------");

        $display("Total image predictions: %0d",
                 prediction_passed + prediction_failed);
        $display("Predictions matched: %0d", prediction_passed);
        $display("Predictions mismatched: %0d", prediction_failed);

        $display("==========================================");

        if ((passed == 100) &&
            (failed == 0) &&
            (prediction_passed == 10) &&
            (prediction_failed == 0)) begin

            $display("PASS: ALL 10 IMAGES VERIFIED SUCCESSFULLY!");

        end
        else begin

            $display("FAIL: ACCELERATOR VERIFICATION FAILED!");

        end

        $finish;

    end

endmodule

