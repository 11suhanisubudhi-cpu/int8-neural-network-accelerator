
module second_layer_controller (
    input wire clk,
    input wire rst,
    input wire start,

    input wire signed [31:0] accumulator,
    input wire signed [31:0] bias_data,

    output wire [5:0] input_address,
    output wire [9:0] weight_address,
    output wire [3:0] bias_address,

    output wire mac_clear,
    output wire mac_enable,

    output reg result_valid,
    output reg [3:0] result_neuron,
    output reg signed [31:0] result_data,

    output reg done
);

    localparam IDLE    = 3'd0;
    localparam CLEAR   = 3'd1;
    localparam COMPUTE = 3'd2;
    localparam STORE   = 3'd3;
    localparam DONE    = 3'd4;

    reg [2:0] state;

    reg [3:0] neuron_index;
    reg [5:0] input_index;

    assign input_address = input_index;

    assign weight_address =
        neuron_index * 10'd64 + input_index;

    assign bias_address = neuron_index;

    assign mac_clear = (state == CLEAR);

    assign mac_enable = (state == COMPUTE);

    always @(posedge clk) begin

        if (rst) begin
            state <= IDLE;
            neuron_index <= 0;
            input_index <= 0;
            result_valid <= 0;
            result_neuron <= 0;
            result_data <= 0;
            done <= 0;
        end

        else begin

            result_valid <= 0;

            case (state)

                IDLE: begin
                    done <= 0;

                    if (start) begin
                        neuron_index <= 0;
                        input_index <= 0;
                        state <= CLEAR;
                    end
                end

                CLEAR: begin
                    input_index <= 0;
                    state <= COMPUTE;
                end

                COMPUTE: begin
                    if (input_index == 6'd63)
                        state <= STORE;
                    else
                        input_index <= input_index + 1'b1;
                end

                STORE: begin
                    result_data <= accumulator + bias_data;
                    result_neuron <= neuron_index;
                    result_valid <= 1;

                    if (neuron_index == 4'd9) begin
                        state <= DONE;
                    end
                    else begin
                        neuron_index <= neuron_index + 1'b1;
                        state <= CLEAR;
                    end
                end

                DONE: begin
                    done <= 1;
                    state <= IDLE;
                end

                default: begin
                    state <= IDLE;
                end

            endcase
        end
    end

endmodule
