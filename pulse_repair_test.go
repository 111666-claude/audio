package audio

import (
	"errors"
	"math"
	"math/rand"
	"reflect"
	"testing"
)

func monoFloat(data []float64) *FloatBuffer {
	return &FloatBuffer{Format: FormatMono44100, Data: append([]float64(nil), data...)}
}

func monoPCMI16(data []int16) *PCMBuffer {
	return &PCMBuffer{Format: FormatMono48000, DataType: DataTypeI16, I16: append([]int16(nil), data...)}
}

func stereoFloat(left, right []float64) *FloatBuffer {
	data := make([]float64, 0, len(left)*2)
	for i := range left {
		data = append(data, left[i], right[i])
	}
	return &FloatBuffer{Format: FormatStereo44100, Data: data}
}

// TestRepairPulses_CentralIsolatedPulseIsRemoved is the fixed requirement:
// a single mono direction [0,0,1,0,0] has its central pulse restored to 0 and
// every other frame left untouched.
func TestRepairPulses_CentralIsolatedPulseIsRemoved(t *testing.T) {
	input := []float64{0, 0, 1, 0, 0}

	for _, tc := range []struct {
		name string
		opts PulseRepairOptions
	}{
		{"default options", PulseRepairOptions{}},
		{"explicit threshold", PulseRepairOptions{Threshold: 4, MaxPulseFrames: 1}},
		{"zero options", PulseRepairOptions{Threshold: 0, MaxPulseFrames: 0}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			buf := monoFloat(input)
			got, intervals, err := RepairPulses(buf, tc.opts)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			want := []float64{0, 0, 0, 0, 0}
			if !reflect.DeepEqual(got.AsFloatBuffer().Data, want) {
				t.Errorf("repaired data = %v, want %v", got.AsFloatBuffer().Data, want)
			}
			if want := []FrameInterval{{Start: 2, End: 3}}; !reflect.DeepEqual(intervals, want) {
				t.Errorf("intervals = %v, want %v", intervals, want)
			}
			// The input buffer must not be mutated.
			if !reflect.DeepEqual(buf.Data, input) {
				t.Errorf("input mutated: %v", buf.Data)
			}
		})
	}
}

// TestRepairPulses_RealDrumHitKeepsPeak confirms that a genuine short drum
// transient is not flattened. The synthetic hit has a sharp attack and a short
// exponential decay, which is exactly the shape a naive peak-clipper destroys.
func TestRepairPulses_RealDrumHitKeepsPeak(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	const frames = 200
	const hitStart = 100

	// Low level room noise so the neighbourhood isn't perfectly silent.
	data := make([]float64, frames)
	for i := range data {
		data[i] = rng.NormFloat64() * 0.003
	}

	// A short percussive hit: hard attack then a fast exponential decay over
	// about 40 frames, with a noisy but still energized tail. The tail matters:
	// it is what distinguishes a drum from a lone digital spike.
	for i := 0; i < 40; i++ {
		env := 0.85 * math.Pow(0.72, float64(i))
		data[hitStart+i] += env
	}
	for i := 40; i < 80; i++ {
		data[hitStart+i] += rng.NormFloat64() * 0.02
	}

	peak := data[hitStart]
	for i := 0; i < 80; i++ {
		if data[hitStart+i] > peak {
			peak = data[hitStart+i]
		}
	}
	peakFrame := 0
	for i := 0; i < 80; i++ {
		if data[hitStart+i] == peak {
			peakFrame = hitStart + i
			break
		}
	}

	buf := monoFloat(data)
	got, intervals, err := RepairPulses(buf, PulseRepairOptions{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(intervals) != 0 {
		t.Fatalf("a real drum transient was repaired as pulses: %v", intervals)
	}
	if !reflect.DeepEqual(got.AsFloatBuffer().Data, data) {
		t.Fatalf("real drum hit was altered")
	}
	if got.AsFloatBuffer().Data[peakFrame] != data[peakFrame] {
		t.Errorf("peak sample at frame %d was altered: got %v want %v",
			peakFrame, got.AsFloatBuffer().Data[peakFrame], data[peakFrame])
	}
}

// TestRepairPulses_DrumHitPlusDigitalPulse mixes a real hit with a one-sample
// digital spike: the spike is repaired, the drum peak survives.
func TestRepairPulses_DrumHitPlusDigitalPulse(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	const frames = 120
	data := make([]float64, frames)
	for i := range data {
		data[i] = rng.NormFloat64() * 0.004
	}
	const hitStart = 20
	for i := 0; i < 30; i++ {
		data[hitStart+i] += 0.8 * math.Pow(0.7, float64(i))
	}
	const spikeFrame = 80
	data[spikeFrame] = 0.97

	buf := monoFloat(data)
	got, intervals, err := RepairPulses(buf, PulseRepairOptions{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	wantIntervals := []FrameInterval{{Start: spikeFrame, End: spikeFrame + 1}}
	if !reflect.DeepEqual(intervals, wantIntervals) {
		t.Fatalf("intervals = %v, want %v (drum hit must not be touched)", intervals, wantIntervals)
	}
	out := got.AsFloatBuffer().Data
	if math.Abs(out[spikeFrame]) > 0.05 {
		t.Errorf("spike was not repaired: %v", out[spikeFrame])
	}
	peakHit := data[hitStart]
	if out[hitStart] != peakHit {
		t.Errorf("drum peak altered: got %v want %v", out[hitStart], peakHit)
	}
	for i := 0; i < frames; i++ {
		if i == spikeFrame {
			continue
		}
		if out[i] != data[i] {
			t.Errorf("frame %d changed from %v to %v", i, data[i], out[i])
		}
	}
}

// TestRepairPulses_SnareNoiseBurstIsPreserved covers a realistic short drum
// sample: a burst of band-limited noise whose amplitude envelope decays. Its
// individual samples fluctuate strongly, but it is a sustained event, so none
// of it should be repaired as an isolated pulse.
func TestRepairPulses_SnareNoiseBurstIsPreserved(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	const frames = 400
	const burstStart = 150

	data := make([]float64, frames)
	for i := range data {
		data[i] = rng.NormFloat64() * 0.003
	}
	// Envelope: sharp rise, exponential decay, ~60 frame body.
	for i := 0; i < 60; i++ {
		env := 0.7 * math.Pow(0.93, float64(i))
		data[burstStart+i] += rng.NormFloat64() * env
	}

	peak := math.Abs(data[burstStart])
	peakFrame := burstStart
	for i := 0; i < 60; i++ {
		if v := math.Abs(data[burstStart+i]); v > peak {
			peak = v
			peakFrame = burstStart + i
		}
	}

	got, intervals, err := RepairPulses(monoFloat(data), PulseRepairOptions{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(intervals) != 0 {
		t.Errorf("snare burst was repaired as pulses: %v", intervals)
	}
	out := got.AsFloatBuffer().Data
	if !reflect.DeepEqual(out, data) {
		t.Errorf("snare burst was altered")
	}
	if out[peakFrame] != data[peakFrame] {
		t.Errorf("snare peak frame %d altered: got %v want %v", peakFrame, out[peakFrame], data[peakFrame])
	}
}

func TestRepairPulses_LeadingAndTrailingEdges(t *testing.T) {
	tests := []struct {
		name  string
		input []float64
		want  []float64
		wantI []FrameInterval
	}{
		{
			name:  "leading pulse sampled-and-held from right",
			input: []float64{1, 0, 0, 0, 0},
			want:  []float64{0, 0, 0, 0, 0},
			wantI: []FrameInterval{{Start: 0, End: 1}},
		},
		{
			name:  "trailing pulse sampled-and-held from left",
			input: []float64{0, 0, 0, 0, 1},
			want:  []float64{0, 0, 0, 0, 0},
			wantI: []FrameInterval{{Start: 4, End: 5}},
		},
		{
			name:  "leading pulse on a non-zero floor",
			input: []float64{1, 0.25, 0.25, 0.25, 0.25},
			want:  []float64{0.25, 0.25, 0.25, 0.25, 0.25},
			wantI: []FrameInterval{{Start: 0, End: 1}},
		},
		{
			name:  "trailing pulse on a non-zero floor",
			input: []float64{0.25, 0.25, 0.25, 0.25, 1},
			want:  []float64{0.25, 0.25, 0.25, 0.25, 0.25},
			wantI: []FrameInterval{{Start: 4, End: 5}},
		},
		{
			name:  "whole buffer is a pulse, no anchor, unchanged",
			input: []float64{1},
			want:  []float64{1},
			wantI: nil,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, intervals, err := RepairPulses(monoFloat(tt.input), PulseRepairOptions{})
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !reflect.DeepEqual(got.AsFloatBuffer().Data, tt.want) {
				t.Errorf("data = %v, want %v", got.AsFloatBuffer().Data, tt.want)
			}
			if !reflect.DeepEqual(intervals, tt.wantI) {
				t.Errorf("intervals = %v, want %v", intervals, tt.wantI)
			}
		})
	}
}

func TestRepairPulses_SilenceIsUntouched(t *testing.T) {
	for _, input := range [][]float64{
		{0, 0, 0, 0, 0},
		{0, 0, 0, 0, 0, 0, 0, 0},
	} {
		got, intervals, err := RepairPulses(monoFloat(input), PulseRepairOptions{})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(intervals) != 0 {
			t.Errorf("silence produced intervals: %v", intervals)
		}
		if !reflect.DeepEqual(got.AsFloatBuffer().Data, input) {
			t.Errorf("silence changed: %v", got.AsFloatBuffer().Data)
		}
	}
}

func TestRepairPulses_SustainedToneIsUntouched(t *testing.T) {
	const frames = 600
	data := make([]float64, frames)
	for i := range data {
		data[i] = 0.5 * math.Sin(2*math.Pi*220*float64(i)/44100)
	}
	got, intervals, err := RepairPulses(monoFloat(data), PulseRepairOptions{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(intervals) != 0 {
		t.Errorf("sustained tone produced intervals: %v", intervals)
	}
	if !reflect.DeepEqual(got.AsFloatBuffer().Data, data) {
		t.Errorf("sustained tone changed")
	}
}

func TestRepairPulses_LongPulseBlockIsNotRepaired(t *testing.T) {
	// A 4 frame bump in a quiet (non-zero) floor is longer than the default
	// MaxPulseFrames of 3, so it is treated as real signal.
	data := make([]float64, 40)
	for i := range data {
		data[i] = 0.01
	}
	for i := 10; i < 14; i++ {
		data[i] = 1
	}

	got, intervals, err := RepairPulses(monoFloat(data), PulseRepairOptions{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(intervals) != 0 {
		t.Errorf("long block was repaired: %v", intervals)
	}
	if !reflect.DeepEqual(got.AsFloatBuffer().Data, data) {
		t.Errorf("long block changed")
	}

	// Raising MaxPulseFrames allows the same block to be repaired.
	got2, intervals2, err := RepairPulses(monoFloat(data), PulseRepairOptions{MaxPulseFrames: 4})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	wantI := []FrameInterval{{Start: 10, End: 14}}
	if !reflect.DeepEqual(intervals2, wantI) {
		t.Fatalf("intervals = %v, want %v", intervals2, wantI)
	}

	out := got2.AsFloatBuffer().Data
	for i := 10; i < 14; i++ {
		if out[i] != 0.01 {
			t.Errorf("frame %d = %v, want floor 0.01", i, out[i])
		}
	}
}

func TestRepairPulses_ThresholdIsConfigurable(t *testing.T) {
	// A moderate bump at frame 10 on top of low level noise.
	rng := rand.New(rand.NewSource(99))
	const frames = 60
	data := make([]float64, frames)
	for i := range data {
		data[i] = rng.NormFloat64() * 0.01
	}
	data[10] = 0.2

	// A high threshold keeps the moderate bump.
	got, intervals, err := RepairPulses(monoFloat(data), PulseRepairOptions{Threshold: 50})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(intervals) != 0 {
		t.Errorf("high threshold repaired a sample: %v", intervals)
	}
	if !reflect.DeepEqual(got.AsFloatBuffer().Data, data) {
		t.Errorf("high threshold changed data")
	}

	// A low threshold repairs it.
	got2, intervals2, err := RepairPulses(monoFloat(data), PulseRepairOptions{Threshold: 3})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if want := []FrameInterval{{Start: 10, End: 11}}; !reflect.DeepEqual(intervals2, want) {
		t.Errorf("intervals = %v, want %v", intervals2, want)
	}
	if math.Abs(got2.AsFloatBuffer().Data[10]) > 0.1 {
		t.Errorf("moderate bump not repaired: %v", got2.AsFloatBuffer().Data[10])
	}
}

func TestRepairPulses_AbsoluteThresholdSilenceFloor(t *testing.T) {
	// With an absolute floor, tiny deviations are ignored even when the
	// neighbourhood has a zero MAD.
	data := []float64{0, 0, 0.02, 0, 0}
	got, intervals, err := RepairPulses(monoFloat(data), PulseRepairOptions{AbsoluteThreshold: 0.1})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(intervals) != 0 {
		t.Errorf("absolute threshold did not suppress tiny pulse: %v", intervals)
	}
	if !reflect.DeepEqual(got.AsFloatBuffer().Data, data) {
		t.Errorf("data changed: %v", got.AsFloatBuffer().Data)
	}
}

func TestRepairPulses_ChannelsAreIndependent(t *testing.T) {
	left := []float64{0, 0, 1, 0, 0}
	right := []float64{0, 0, 0, 0, 0}

	got, intervals, err := RepairPulses(stereoFloat(left, right), PulseRepairOptions{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	out := got.AsFloatBuffer().Data
	for f := 0; f < len(left); f++ {
		if out[2*f] != 0 {
			t.Errorf("left frame %d = %v, want 0", f, out[2*f])
		}
		if out[2*f+1] != 0 {
			t.Errorf("right frame %d = %v, want 0", f, out[2*f+1])
		}
	}
	if want := []FrameInterval{{Start: 2, End: 3}}; !reflect.DeepEqual(intervals, want) {
		t.Errorf("intervals = %v, want %v", intervals, want)
	}
}

func TestRepairPulses_PerChannelIntervalsAreMerged(t *testing.T) {
	left := []float64{0, 0, 1, 0, 0, 0, 0, 0}
	right := []float64{0, 0, 0, 0, 0, 1, 0, 0}

	got, intervals, err := RepairPulses(stereoFloat(left, right), PulseRepairOptions{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	want := []FrameInterval{{Start: 2, End: 3}, {Start: 5, End: 6}}
	if !reflect.DeepEqual(intervals, want) {
		t.Errorf("intervals = %v, want %v", intervals, want)
	}
	out := got.AsFloatBuffer().Data
	for f := 0; f < len(left); f++ {
		if out[2*f] != 0 || out[2*f+1] != 0 {
			t.Errorf("frame %d not repaired: (%v, %v)", f, out[2*f], out[2*f+1])
		}
	}
}

func TestRepairPulses_NormalInputUnchanged(t *testing.T) {
	tests := []struct {
		name  string
		input []float64
	}{
		{"ramp", []float64{0, 0.1, 0.2, 0.3, 0.4, 0.5}},
		{"constant", []float64{0.2, 0.2, 0.2, 0.2, 0.2}},
		{"single sample", []float64{0.4}},
		{"two samples", []float64{0.1, 0.1}},
		{"empty", []float64{}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, intervals, err := RepairPulses(monoFloat(tt.input), PulseRepairOptions{})
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if len(intervals) != 0 {
				t.Errorf("normal input produced intervals: %v", intervals)
			}
			if tt.input == nil {
				if got.AsFloatBuffer().Data != nil {
					t.Errorf("expected nil data, got %v", got.AsFloatBuffer().Data)
				}
				return
			}
			if !reflect.DeepEqual(got.AsFloatBuffer().Data, tt.input) {
				t.Errorf("normal input changed: %v", got.AsFloatBuffer().Data)
			}
		})
	}
}

func TestRepairPulses_PCMBufferI16(t *testing.T) {
	input := []int16{0, 0, 32000, 0, 0}
	got, intervals, err := monoPCMI16(input).RepairPulses(PulseRepairOptions{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	want := []int16{0, 0, 0, 0, 0}
	if !reflect.DeepEqual(got.I16, want) {
		t.Errorf("I16 = %v, want %v", got.I16, want)
	}
	if got.DataType != DataTypeI16 {
		t.Errorf("data type changed to %v", got.DataType)
	}
	if want := []FrameInterval{{Start: 2, End: 3}}; !reflect.DeepEqual(intervals, want) {
		t.Errorf("intervals = %v, want %v", intervals, want)
	}
}

func TestRepairPulses_PCMBufferRoundTripsAllTypes(t *testing.T) {
	tests := []struct {
		name     string
		dataType PCMDataFormat
		build    func() *PCMBuffer
		read     func(*PCMBuffer) []float64
	}{
		{
			name:     "i8",
			dataType: DataTypeI8,
			build: func() *PCMBuffer {
				return &PCMBuffer{Format: FormatMono44100, DataType: DataTypeI8, I8: []int8{0, 0, 100, 0, 0}}
			},
			read: func(b *PCMBuffer) []float64 {
				out := make([]float64, len(b.I8))
				for i, v := range b.I8 {
					out[i] = float64(v)
				}
				return out
			},
		},
		{
			name:     "i32",
			dataType: DataTypeI32,
			build: func() *PCMBuffer {
				return &PCMBuffer{Format: FormatMono44100, DataType: DataTypeI32, I32: []int32{0, 0, 1000000, 0, 0}}
			},
			read: func(b *PCMBuffer) []float64 {
				out := make([]float64, len(b.I32))
				for i, v := range b.I32 {
					out[i] = float64(v)
				}
				return out
			},
		},
		{
			name:     "f32",
			dataType: DataTypeF32,
			build: func() *PCMBuffer {
				return &PCMBuffer{Format: FormatMono44100, DataType: DataTypeF32, F32: []float32{0, 0, 0.9, 0, 0}}
			},
			read: func(b *PCMBuffer) []float64 {
				out := make([]float64, len(b.F32))
				for i, v := range b.F32 {
					out[i] = float64(v)
				}
				return out
			},
		},
		{
			name:     "f64",
			dataType: DataTypeF64,
			build: func() *PCMBuffer {
				return &PCMBuffer{Format: FormatMono44100, DataType: DataTypeF64, F64: []float64{0, 0, 0.9, 0, 0}}
			},
			read: func(b *PCMBuffer) []float64 { return b.F64 },
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			buf := tt.build()
			got, intervals, err := RepairPulses(buf, PulseRepairOptions{})
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			out := tt.read(got.(*PCMBuffer))
			if out[2] != 0 {
				t.Errorf("pulse not repaired: center = %v", out[2])
			}
			for i := range out {
				if i != 2 && out[i] != 0 {
					t.Errorf("frame %d changed to %v", i, out[i])
				}
			}
			if want := []FrameInterval{{Start: 2, End: 3}}; !reflect.DeepEqual(intervals, want) {
				t.Errorf("intervals = %v, want %v", intervals, want)
			}
		})
	}
}

func TestRepairPulses_BufferTypePreserved(t *testing.T) {
	t.Run("Float32Buffer", func(t *testing.T) {
		buf := &Float32Buffer{Format: FormatMono44100, Data: []float32{0, 0, 1, 0, 0}}
		got, intervals, err := buf.RepairPulses(PulseRepairOptions{})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if want := []float32{0, 0, 0, 0, 0}; !reflect.DeepEqual(got.Data, want) {
			t.Errorf("data = %v, want %v", got.Data, want)
		}
		if want := []FrameInterval{{Start: 2, End: 3}}; !reflect.DeepEqual(intervals, want) {
			t.Errorf("intervals = %v, want %v", intervals, want)
		}
	})

	t.Run("IntBuffer", func(t *testing.T) {
		buf := &IntBuffer{Format: FormatMono44100, SourceBitDepth: 16, Data: []int{0, 0, 1000, 0, 0}}
		got, intervals, err := buf.RepairPulses(PulseRepairOptions{})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if want := []int{0, 0, 0, 0, 0}; !reflect.DeepEqual(got.Data, want) {
			t.Errorf("data = %v, want %v", got.Data, want)
		}
		if got.SourceBitDepth != 16 {
			t.Errorf("bit depth changed to %d", got.SourceBitDepth)
		}
		if want := []FrameInterval{{Start: 2, End: 3}}; !reflect.DeepEqual(intervals, want) {
			t.Errorf("intervals = %v, want %v", intervals, want)
		}
	})
}

func TestRepairPulses_InvalidFormats(t *testing.T) {
	tests := []struct {
		name string
		buf  Buffer
	}{
		{
			name: "nil buffer",
			buf:  nil,
		},
		{
			name: "nil format",
			buf:  &FloatBuffer{Data: []float64{0, 1, 0}},
		},
		{
			name: "zero channels",
			buf:  &FloatBuffer{Format: &Format{NumChannels: 0, SampleRate: 44100}, Data: []float64{0, 1, 0}},
		},
		{
			name: "negative channels",
			buf:  &FloatBuffer{Format: &Format{NumChannels: -1, SampleRate: 44100}, Data: []float64{0, 1, 0}},
		},
		{
			name: "pcm nil format",
			buf:  &PCMBuffer{DataType: DataTypeI16, I16: []int16{0, 1, 0}},
		},
		{
			name: "pcm unknown data type",
			buf:  &PCMBuffer{Format: FormatMono44100, DataType: DataTypeUnknown},
		},
		{
			name: "pcm invalid channels",
			buf:  &PCMBuffer{Format: &Format{NumChannels: 0}, DataType: DataTypeI16, I16: []int16{0, 1, 0}},
		},
		{
			name: "nan sample",
			buf:  &FloatBuffer{Format: FormatMono44100, Data: []float64{0, math.NaN(), 0}},
		},
		{
			name: "inf sample",
			buf:  &FloatBuffer{Format: FormatMono44100, Data: []float64{0, math.Inf(1), 0}},
		},
		{
			name: "nan float32 sample",
			buf:  &Float32Buffer{Format: FormatMono44100, Data: []float32{0, float32(math.Inf(-1)), 0}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, _, err := RepairPulses(tt.buf, PulseRepairOptions{})
			if err == nil {
				t.Fatalf("expected an error, got nil")
			}
			if !errors.Is(err, ErrInvalidPulseFormat) && !errors.Is(err, ErrNonFinitePulseSample) {
				t.Errorf("unexpected error type: %v", err)
			}
		})
	}
}

func TestRepairPulses_InvalidOptions(t *testing.T) {
	tests := []struct {
		name string
		opts PulseRepairOptions
	}{
		{"negative threshold", PulseRepairOptions{Threshold: -1}},
		{"negative max frames", PulseRepairOptions{MaxPulseFrames: -1}},
		{"negative neighbourhood", PulseRepairOptions{NeighborhoodFrames: -1}},
		{"negative absolute threshold", PulseRepairOptions{AbsoluteThreshold: -1}},
		{"neighbourhood too small", PulseRepairOptions{MaxPulseFrames: 10, NeighborhoodFrames: 5}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, _, err := RepairPulses(monoFloat([]float64{0, 1, 0}), tt.opts); !errors.Is(err, ErrInvalidPulseOptions) {
				t.Errorf("expected ErrInvalidPulseOptions, got %v", err)
			}
		})
	}
}

func TestRepairPulses_UnsupportedBufferType(t *testing.T) {
	if _, _, err := RepairPulses(customBufferValue(), PulseRepairOptions{}); !errors.Is(err, ErrInvalidPulseFormat) {
		t.Errorf("expected ErrInvalidPulseFormat, got %v", err)
	}
}

// unimplementedBuffer is used to verify the unsupported type guard.
type unimplementedBuffer struct{}

func (u *unimplementedBuffer) PCMFormat() *Format              { return FormatMono44100 }
func (u *unimplementedBuffer) NumFrames() int                  { return 0 }
func (u *unimplementedBuffer) AsFloatBuffer() *FloatBuffer     { return nil }
func (u *unimplementedBuffer) AsFloat32Buffer() *Float32Buffer { return nil }
func (u *unimplementedBuffer) AsIntBuffer() *IntBuffer         { return nil }
func (u *unimplementedBuffer) Clone() Buffer                   { return u }

func customBufferValue() Buffer { return &unimplementedBuffer{} }

func TestFrameIntervalHelpers(t *testing.T) {
	tests := []struct {
		interval FrameInterval
		len      int
		empty    bool
	}{
		{FrameInterval{2, 3}, 1, false},
		{FrameInterval{2, 5}, 3, false},
		{FrameInterval{2, 2}, 0, true},
		{FrameInterval{5, 2}, 0, true},
	}
	for _, tt := range tests {
		if got := tt.interval.Len(); got != tt.len {
			t.Errorf("%v.Len() = %d, want %d", tt.interval, got, tt.len)
		}
		if got := tt.interval.Frames(); got != tt.len {
			t.Errorf("%v.Frames() = %d, want %d", tt.interval, got, tt.len)
		}
		if got := tt.interval.Empty(); got != tt.empty {
			t.Errorf("%v.Empty() = %v, want %v", tt.interval, got, tt.empty)
		}
	}
}

func TestRepairPulses_MethodFormMatchesFunction(t *testing.T) {
	input := []float64{0, 0, 1, 0, 0}
	buf := monoFloat(input)

	gotFn, intervalsFn, err := RepairPulses(buf, PulseRepairOptions{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	gotMethod, intervalsMethod, err := buf.RepairPulses(PulseRepairOptions{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if !reflect.DeepEqual(gotFn.AsFloatBuffer().Data, gotMethod.Data) {
		t.Errorf("method and function disagree: %v vs %v", gotFn.AsFloatBuffer().Data, gotMethod.Data)
	}
	if !reflect.DeepEqual(intervalsFn, intervalsMethod) {
		t.Errorf("intervals disagree: %v vs %v", intervalsFn, intervalsMethod)
	}
}
