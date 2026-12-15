`timescale 1ns/1ps

module user_image_tb;

    reg clk;
    reg rst;
    reg start;

    wire signed [7:0] pixel_data;
    wire [9:0] pixel_address;
    wire result_valid;
    wire [3:0] result_neuron;
    wire signed [31:0] result_data;
    wire done;

    reg signed [7:0] pixel_memory [0:783];
    reg signed [31:0] captured_logits [0:9];
    reg received [0:9];

    integer cycles;
    integer i;
    integer max_index;
    integer received_count;
    reg signed [31:0] max_logit;

    initial begin
        $readmemh("shared/mem/user_input.mem", pixel_memory);
    end

    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    assign pixel_data = pixel_memory[pixel_address];

    mnist_accelerator_b dut (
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

    initial begin
        rst = 1;
        start = 0;
        cycles = 0;
        received_count = 0;

        for (i = 0; i < 10; i = i + 1) begin
            captured_logits[i] = 0;
            received[i] = 0;
        end

        repeat (4) @(negedge clk);
        rst = 0;

        @(negedge clk);
        start = 1;

        @(negedge clk);
        start = 0;
    end

    always @(posedge clk) begin
        if (rst) begin
            cycles <= 0;
        end
        else begin
            if (!done)
                cycles <= cycles + 1;

            if (result_valid) begin
                captured_logits[result_neuron] = result_data;

                if (!received[result_neuron]) begin
                    received[result_neuron] = 1;
                    received_count = received_count + 1;
                end

                $display("LOGIT %0d %0d",
                         result_neuron, result_data);
            end
        end
    end

    initial begin
        wait(done === 1'b1);
        wait(received_count == 10);
        @(negedge clk);

        max_index = 0;
        max_logit = captured_logits[0];

        for (i = 1; i < 10; i = i + 1) begin
            if (captured_logits[i] > max_logit) begin
                max_logit = captured_logits[i];
                max_index = i;
            end
        end

        $display("--------------------------------");
        $display("OUTPUTS RECEIVED %0d/10", received_count);
        $display("PREDICTION %0d", max_index);
        $display("CYCLES %0d", cycles);
        $display("--------------------------------");

        $finish;
    end

    initial begin
        #2000000;
        $display("ERROR: Simulation timeout.");
        $finish;
    end

endmodule