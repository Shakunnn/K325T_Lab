`timescale 1ns/1ps
module tb;
    localparam integer N=6;
    logic clk=0, rst_n=0, start=0;
    logic [511:0] x_data;
    logic [255:0] w_data;
    logic w_valid=0, w_ready;
    logic signed [31:0] y_data;
    logic [5:0] y_row;
    logic y_valid, y_ready=0, busy, done;
    logic [511:0] xs [0:N-1];
    logic [255:0] ws [0:128*N-1];
    logic signed [31:0] ys [0:64*N-1];
    logic held, accepted;
    logic [37:0] held_y;
    integer wc, rc, cycles, total;
    always #5 clk = ~clk;
    matvec64 dut (.*);
    initial begin
        if (!$fopen("sim/x.mem","r") || !$fopen("sim/w.mem","r") || !$fopen("sim/y.mem","r"))
            $fatal(1, "Run from K325T_Lab directory; sim/*.mem required.");
        $readmemh("sim/x.mem", xs);
        $readmemh("sim/w.mem", ws);
        $readmemh("sim/y.mem", ys);
        repeat(4) @(negedge clk);
        rst_n=1; total=0;
        for (integer tc=0; tc<N; tc=tc+1) begin
            x_data=xs[tc]; start=1;
            @(negedge clk);
            start=0; wc=0; rc=0; cycles=0; held=0;
            while (done !== 1'b1) begin
                if (cycles > 4000) $fatal(1, "Timeout");
                // Stable input until accepted. Deliberately stall both sides.
                if (!w_valid && wc<128 && (tc==0 || $urandom_range(3)!=0)) begin
                    w_valid=1;
                    w_data=ws[tc*128+wc];
                end
                y_ready=(tc==0 || $urandom_range(2)!=0);
                @(posedge clk);
                if (busy !== 1'b1) $fatal(1,"Unexpected idle");
                if (held && (y_valid !== 1'b1 || {y_row,y_data} !== held_y))
                    $fatal(1,"Changed stalled output");
                held=y_valid && !y_ready;
                held_y={y_row,y_data};
                accepted=w_valid && w_ready;
                if (accepted) wc=wc+1;
                if (y_valid && y_ready) begin
                    if (rc>=64 || y_row !== rc[5:0] || y_data !== ys[64*tc+rc])
                        $fatal(1,"case=%0d row=%0d got=%0d expected=%0d",
                               tc,rc,y_data,ys[64*tc+rc]);
                    rc=rc+1;
                end
                cycles=cycles+1;
                @(negedge clk);
                if (accepted) w_valid=0;
            end
            if (wc!=128 || rc!=64 || busy) $fatal(1,"Incomplete transaction");
            total=total+rc;
            $display("case %0d PASS: %0d rows, %0d beats, %0d cycles",tc,rc,wc,cycles);
        end
        $display("PASS: %0d/%0d signed INT32 outputs matched.",total,64*N);
        $finish;
    end
endmodule
