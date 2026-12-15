
`timescale 1ns/1ps

module activation_quantizer_tb;

    reg signed [31:0] z1;
    wire signed [7:0] activation;

    reg signed [31:0] expected_z1 [0:63];
    reg [7:0] expected_activation [0:63];

    integer i;
    integer pass_count;
    integer fail_count;

    activation_quantizer DUT (
        .z1(z1),
        .activation(activation)
    );

    initial begin

        $display("ACTIVATION QUANTIZER VERIFICATION");
        $display("=================================");

        $readmemh("shared/mem/expected_z1.mem", expected_z1);
        $readmemh("shared/mem/expected_activations.mem",
                  expected_activation);

        pass_count = 0;
        fail_count = 0;

        for (i = 0; i < 64; i = i + 1) begin

            z1 = expected_z1[i];

            #1;

            $display(
                "Neuron %0d | Z1: %0d | Verilog: %0d | Python: %0d",
                i,
                z1,
                activation,
                expected_activation[i]
            );

            if (activation == expected_activation[i])
                pass_count = pass_count + 1;

            else
                fail_count = fail_count + 1;

        end

        $display("\n=================================");
        $display("TOTAL: %0d", pass_count + fail_count);
        $display("PASSED: %0d", pass_count);
        $display("FAILED: %0d", fail_count);

        if (pass_count == 64 && fail_count == 0)
            $display("\nPASS: ALL 64 ACTIVATIONS MATCH PYTHON!");

        else
            $display("\nFAIL: ACTIVATION MISMATCH DETECTED!");

        $display("=================================");

        $finish;

    end

endmodule

