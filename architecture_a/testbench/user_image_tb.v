
module user_image_tb;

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

    integer cycles;
    integer i;
    integer predicted_digit;
    integer max_logit;

    reg signed [31:0] logits [0:9];

    assign pixel_data = pixel_memory[pixel_address];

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

    always #5 clk = ~clk;

    // Count clock cycles during inference.
    always @(posedge clk) begin
        if (start || !done)
            cycles = cycles + 1;
    end

    initial begin

        clk = 0;
        rst = 1;
        start = 0;
        cycles = 0;

        predicted_digit = 0;
        max_logit = -2147483647;

        $readmemh("shared/mem/user_input.mem", pixel_memory);

        #20;
        @(negedge clk);
        rst = 0;

        @(negedge clk);
        start = 1;

        @(negedge clk);
        start = 0;

        // Collect all ten logits.
        for (i = 0; i < 10; i = i + 1) begin

            wait(result_valid == 1'b1);
            #1;

            logits[result_neuron] = result_data;

            $display("LOGIT %0d %0d",
                     result_neuron, result_data);

            if (result_data > max_logit) begin
                max_logit = result_data;
                predicted_digit = result_neuron;
            end

            wait(result_valid == 1'b0);

        end

        wait(done == 1'b1);

        $display("PREDICTION %0d", predicted_digit);
        $display("CYCLES %0d", cycles);

        $finish;

    end

    initial begin
        #100000000;
        $display("ERROR: SIMULATION TIMEOUT");
        $finish;
    end

endmodule

