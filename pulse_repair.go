package audio

import (
	"errors"
	"fmt"
	"math"
	"sort"
)

var (
	// ErrInvalidPulseFormat is returned when a buffer can't be inspected for
	// pulse repair: nil buffer, missing format, invalid channel count, unknown
	// PCM data type, or unsupported buffer implementation.
	ErrInvalidPulseFormat = errors.New("audio: invalid format for pulse repair")
	// ErrInvalidPulseOptions is returned when pulse repair options are invalid.
	ErrInvalidPulseOptions = errors.New("audio: invalid pulse repair options")
	// ErrNonFinitePulseSample is returned when the input contains NaN or an
	// infinity. Pulse repair deliberately refuses ambiguous numeric input.
	ErrNonFinitePulseSample = errors.New("audio: pulse repair requires finite samples")
)

const (
	defaultPulseThreshold  = 6.0
	defaultMaxPulseFrames  = 3
	defaultPulseNeighbours = 24
	// madToSigma converts a median absolute deviation into a Gaussian
	// equivalent standard deviation. Without this correction the MAD of a
	// small window is biased low and ordinary noise samples would be flagged.
	madToSigma = 1.4826
	// isolationRatio is the multiple of the neighbourhood RMS that a run's peak
	// deviation must reach for the run to count as an isolated pulse. Digital
	// spikes stand an order of magnitude above the RMS of their surroundings,
	// while drum decays and noise-burst transients stay well under it, even
	// though a noisy burst can have a large crest factor of its own.
	// See isIsolatedPulse.
	isolationRatio = 20.0
	// isolationNeighbours is the half width, in frames, of the window used for
	// the isolation contrast. It is wide compared to a pulse: real percussion
	// stays continuously energetic for tens of frames, while a digital pulse
	// is a single isolated jump.
	isolationNeighbours = 24
)

// PulseRepairOptions configures RepairPulses.
//
// Detection is done independently for every channel. A frame is a candidate
// when its distance from the local median is larger than both Threshold times
// the local median absolute deviation (MAD) and AbsoluteThreshold. A candidate
// run longer than MaxPulseFrames is considered genuine program material, not a
// pulse, and is left untouched. This keeps sustained tones and longer drum
// transients from being flattened.
//
// The zero value is a valid configuration and selects conservative defaults.
type PulseRepairOptions struct {
	// Threshold is the multiple of the robust local standard deviation (the
	// local MAD scaled by 1.4826) that a sample must exceed to be considered an
	// outlier. Zero selects the default (6). It has no effect in locally
	// silent/constant neighbourhoods where the MAD is zero; there the
	// AbsoluteThreshold rule applies.
	Threshold float64

	// MaxPulseFrames is the longest run of frames, per channel, that may be
	// repaired. Runs longer than this are treated as real signal. Zero selects
	// the default (3). Values must be positive once resolved.
	MaxPulseFrames int

	// NeighborhoodFrames is the half width, in frames, of the local window used
	// to estimate the median and MAD. Zero selects the default (24), widened to
	// max(24, 2*MaxPulseFrames). A wider window makes the scale estimate more
	// robust and avoids flagging ordinary noise. It must be at least
	// MaxPulseFrames+2 when explicitly set.
	NeighborhoodFrames int

	// AbsoluteThreshold is an additional floor, expressed in the buffer's
	// native sample units, that a deviation must exceed. The default of zero
	// still requires a non-zero deviation, so digital silence is never treated
	// as a pulse.
	AbsoluteThreshold float64
}

// FrameInterval is a half open range of audio frames [Start, End).

// FrameInterval is a half open range of audio frames [Start, End).
type FrameInterval struct {
	Start int
	End   int
}

// Len returns the number of frames covered by the interval.
func (i FrameInterval) Len() int {
	if i.End < i.Start {
		return 0
	}
	return i.End - i.Start
}

// Frames is an alias for Len.
func (i FrameInterval) Frames() int { return i.Len() }

// Empty reports whether the interval covers no frames.
func (i FrameInterval) Empty() bool { return i.Len() == 0 }

// RepairPulses detects and reconstructs isolated samples and short pulses in
// an audio buffer.
//
// The input buffer is never modified. A new buffer of the same concrete type
// and format is returned, with repaired frames replaced by a linear
// interpolation between the closest valid sample on either side of the
// interval. An interval touching the start or end of the buffer is rebuilt
// from the single available side (sample-and-hold). An interval with no valid
// samples on either side is not changed. Channels are analysed independently;
// the returned intervals are the union of the repaired frame intervals across
// all channels.
//
// For valid input with no detected pulses, the returned buffer is an exact copy
// of the input and the interval slice is empty.
func RepairPulses(buf Buffer, opts PulseRepairOptions) (Buffer, []FrameInterval, error) {
	if buf == nil {
		return nil, nil, fmt.Errorf("%w: nil buffer", ErrInvalidPulseFormat)
	}

	opts, err := opts.normalized()
	if err != nil {
		return nil, nil, err
	}

	target, err := newRepairTarget(buf)
	if err != nil {
		return nil, nil, err
	}

	if target.frames == 0 {
		return target.result(), nil, nil
	}

	var intervals []FrameInterval
	channel := make([]float64, target.frames)

	for c := 0; c < target.channels; c++ {
		for f := 0; f < target.frames; f++ {
			channel[f] = target.samples[f*target.channels+c]
		}

		pulses := detectPulses(channel, opts)
		for _, pulse := range pulses {
			if !hasReconstructionAnchor(channel, pulse) {
				continue
			}
			reconstructPulse(channel, pulse)
			intervals = append(intervals, pulse)
		}

		for f := 0; f < target.frames; f++ {
			target.samples[f*target.channels+c] = channel[f]
		}
	}

	return target.result(), mergeIntervals(intervals), nil
}

// RepairPulses is the PCMBuffer method form of the package level function.
func (b *PCMBuffer) RepairPulses(opts PulseRepairOptions) (*PCMBuffer, []FrameInterval, error) {
	out, intervals, err := RepairPulses(b, opts)
	if err != nil {
		return nil, nil, err
	}
	return out.(*PCMBuffer), intervals, nil
}

// RepairPulses is the FloatBuffer method form of the package level function.
func (b *FloatBuffer) RepairPulses(opts PulseRepairOptions) (*FloatBuffer, []FrameInterval, error) {
	out, intervals, err := RepairPulses(b, opts)
	if err != nil {
		return nil, nil, err
	}
	return out.(*FloatBuffer), intervals, nil
}

// RepairPulses is the Float32Buffer method form of the package level function.
func (b *Float32Buffer) RepairPulses(opts PulseRepairOptions) (*Float32Buffer, []FrameInterval, error) {
	out, intervals, err := RepairPulses(b, opts)
	if err != nil {
		return nil, nil, err
	}
	return out.(*Float32Buffer), intervals, nil
}

// RepairPulses is the IntBuffer method form of the package level function.
func (b *IntBuffer) RepairPulses(opts PulseRepairOptions) (*IntBuffer, []FrameInterval, error) {
	out, intervals, err := RepairPulses(b, opts)
	if err != nil {
		return nil, nil, err
	}
	return out.(*IntBuffer), intervals, nil
}

// normalized fills in defaults and validates the options.
func (o PulseRepairOptions) normalized() (PulseRepairOptions, error) {
	if o.Threshold < 0 {
		return o, fmt.Errorf("%w: Threshold must not be negative", ErrInvalidPulseOptions)
	}
	if o.MaxPulseFrames < 0 {
		return o, fmt.Errorf("%w: MaxPulseFrames must not be negative", ErrInvalidPulseOptions)
	}
	if o.NeighborhoodFrames < 0 {
		return o, fmt.Errorf("%w: NeighborhoodFrames must not be negative", ErrInvalidPulseOptions)
	}
	if o.AbsoluteThreshold < 0 {
		return o, fmt.Errorf("%w: AbsoluteThreshold must not be negative", ErrInvalidPulseOptions)
	}

	if o.Threshold == 0 {
		o.Threshold = defaultPulseThreshold
	}
	if o.MaxPulseFrames == 0 {
		o.MaxPulseFrames = defaultMaxPulseFrames
	}
	if o.NeighborhoodFrames == 0 {
		o.NeighborhoodFrames = defaultPulseNeighbours
		if auto := 2 * o.MaxPulseFrames; auto > o.NeighborhoodFrames {
			o.NeighborhoodFrames = auto
		}
	} else if o.NeighborhoodFrames < o.MaxPulseFrames+2 {
		return o, fmt.Errorf("%w: NeighborhoodFrames must be at least MaxPulseFrames+2", ErrInvalidPulseOptions)
	}

	return o, nil
}

// detectPulses finds candidate pulse intervals for one channel.
func detectPulses(channel []float64, opts PulseRepairOptions) []FrameInterval {
	n := len(channel)
	if n == 0 {
		return nil
	}

	radius := opts.NeighborhoodFrames
	// At the very least the window has to contain the candidate itself.
	if radius < 1 {
		radius = 1
	}
	if radius > n-1 {
		radius = n - 1
	}

	scratch := make([]float64, 2*radius+1)
	deviations := make([]float64, 2*radius+1)
	flagged := make([]bool, n)

	for i := 0; i < n; i++ {
		lo := i - radius
		if lo < 0 {
			lo = 0
		}
		hi := i + radius
		if hi >= n {
			hi = n - 1
		}

		count := hi - lo + 1
		window := scratch[:count]
		for j := lo; j <= hi; j++ {
			window[j-lo] = channel[j]
		}
		median := medianOfSorted(window)

		for j := lo; j <= hi; j++ {
			deviations[j-lo] = math.Abs(channel[j] - median)
		}
		mad := medianOfSorted(deviations[:count])
		sigma := madToSigma * mad

		deviation := math.Abs(channel[i] - median)
		if sigma == 0 {
			// A silent or perfectly constant neighbourhood has no usable
			// scale. Require a strictly non-zero, above-floor deviation so
			// digital silence can never be repaired.
			flagged[i] = deviation > opts.AbsoluteThreshold
			continue
		}
		flagged[i] = deviation > opts.Threshold*sigma && deviation > opts.AbsoluteThreshold
	}

	// Group contiguous candidates. A run longer than MaxPulseFrames is real
	// signal (a sustained tone, a longer transient, or a block boundary) and is
	// left untouched as a whole. A short run that has a genuine continuation
	// outside it (a drum attack, a note onset) is also left untouched.
	var intervals []FrameInterval
	for i := 0; i < n; {
		if !flagged[i] {
			i++
			continue
		}
		end := i + 1
		for end < n && flagged[end] {
			end++
		}
		if end-i <= opts.MaxPulseFrames && isIsolatedPulse(channel, i, end) {
			intervals = append(intervals, FrameInterval{Start: i, End: end})
		}
		i = end
	}
	return intervals
}

// isIsolatedPulse reports whether a short candidate run stands clearly above
// the energy of its wider neighbourhood.
//
// A digital error pulse is a single large excursion surrounded by otherwise
// ordinary audio. A real percussive transient (a drum attack, a noise burst) is
// also large, but the signal around it stays energized for tens of frames: the
// transient is continuous with its own decay. Comparing the run's peak
// deviation against the RMS deviation of the surrounding valid samples
// separates the two cleanly. RMS is used rather than the single largest
// neighbour because noisy percussion has occasional large samples of its own,
// and a wide window is used because a real hit's energy lasts far longer than
// the pulse itself. This is a local contrast test, not a global peak clip, so
// a real hit keeps its peak.
func isIsolatedPulse(channel []float64, start, end int) bool {
	n := len(channel)
	radius := isolationNeighbours
	lo := start - radius
	if lo < 0 {
		lo = 0
	}
	hi := end - 1 + radius
	if hi >= n {
		hi = n - 1
	}

	neighbours := make([]float64, 0, hi-lo+1-(end-start))
	for j := lo; j <= hi; j++ {
		if j < start || j >= end {
			neighbours = append(neighbours, channel[j])
		}
	}
	if len(neighbours) == 0 {
		// Nothing to compare against: leave the run alone.
		return false
	}
	baseline := medianOfSorted(neighbours)

	peak := 0.0
	for i := start; i < end; i++ {
		if d := math.Abs(channel[i] - baseline); d > peak {
			peak = d
		}
	}
	if peak == 0 {
		return false
	}

	sumSquares := 0.0
	for _, v := range neighbours {
		d := v - baseline
		sumSquares += d * d
	}
	rms := math.Sqrt(sumSquares / float64(len(neighbours)))
	if rms == 0 {
		// The neighbourhood is perfectly flat: the run is isolated by
		// definition (the caller's absolute floor still guards silence).
		return true
	}
	return peak > isolationRatio*rms
}

// medianOfSorted sorts values in place and returns their median.
func medianOfSorted(values []float64) float64 {
	if len(values) == 0 {
		return 0
	}
	sort.Float64s(values)
	middle := len(values) / 2
	if len(values)%2 == 1 {
		return values[middle]
	}
	return (values[middle-1] + values[middle]) / 2
}

// hasReconstructionAnchor reports whether at least one valid sample exists
// immediately outside the interval.
func hasReconstructionAnchor(channel []float64, interval FrameInterval) bool {
	if interval.Start > 0 {
		return true
	}
	return interval.End < len(channel)
}

// reconstructPulse rebuilds an interval from the valid samples on either side.
// With both sides available it interpolates linearly; with a single side it
// holds that value. The caller guarantees an anchor exists.
func reconstructPulse(channel []float64, interval FrameInterval) {
	n := len(channel)
	start := interval.Start
	end := interval.End
	if start < 0 {
		start = 0
	}
	if end > n {
		end = n
	}
	if start >= end {
		return
	}

	hasLeft := start > 0
	hasRight := end < n

	switch {
	case hasLeft && hasRight:
		left := channel[start-1]
		right := channel[end]
		span := end - (start - 1)
		for i := start; i < end; i++ {
			t := float64(i-(start-1)) / float64(span)
			channel[i] = left + (right-left)*t
		}
	case hasLeft:
		value := channel[start-1]
		for i := start; i < end; i++ {
			channel[i] = value
		}
	case hasRight:
		value := channel[end]
		for i := start; i < end; i++ {
			channel[i] = value
		}
	}
}

// mergeIntervals returns the sorted union of intervals, merging overlapping
// and directly adjacent ones. This is how per-channel decisions become the
// frame intervals reported to the caller.
func mergeIntervals(intervals []FrameInterval) []FrameInterval {
	if len(intervals) == 0 {
		return nil
	}
	sort.Slice(intervals, func(i, j int) bool {
		if intervals[i].Start == intervals[j].Start {
			return intervals[i].End < intervals[j].End
		}
		return intervals[i].Start < intervals[j].Start
	})

	merged := make([]FrameInterval, 0, len(intervals))
	for _, interval := range intervals {
		if interval.Empty() {
			continue
		}
		if len(merged) == 0 || interval.Start > merged[len(merged)-1].End {
			merged = append(merged, interval)
			continue
		}
		if interval.End > merged[len(merged)-1].End {
			merged[len(merged)-1].End = interval.End
		}
	}
	return merged
}

// repairTarget is an interleaved float64 working view of a buffer together with
// a builder that produces a repaired buffer of the original concrete type.
type repairTarget struct {
	channels int
	frames   int
	samples  []float64 // interleaved, frames*channels long
	// result builds the output buffer from the current working samples.
	result func() Buffer
}

// newRepairTarget validates and extracts the buffer into a working view.
func newRepairTarget(buf Buffer) (*repairTarget, error) {
	switch b := buf.(type) {
	case *PCMBuffer:
		return newPCMRepairTarget(b)
	case *FloatBuffer:
		return newFloatRepairTarget(b)
	case *Float32Buffer:
		return newFloat32RepairTarget(b)
	case *IntBuffer:
		return newIntRepairTarget(b)
	default:
		return nil, fmt.Errorf("%w: unsupported buffer type %T", ErrInvalidPulseFormat, buf)
	}
}

func newPCMRepairTarget(b *PCMBuffer) (*repairTarget, error) {
	if b == nil || b.Format == nil {
		return nil, fmt.Errorf("%w: nil PCM buffer or format", ErrInvalidPulseFormat)
	}
	channels := b.Format.NumChannels
	if channels <= 0 {
		return nil, fmt.Errorf("%w: invalid channel count %d", ErrInvalidPulseFormat, channels)
	}

	var raw []float64
	switch b.DataType {
	case DataTypeI8:
		raw = make([]float64, len(b.I8))
		for i, v := range b.I8 {
			raw[i] = float64(v)
		}
	case DataTypeI16:
		raw = make([]float64, len(b.I16))
		for i, v := range b.I16 {
			raw[i] = float64(v)
		}
	case DataTypeI32:
		raw = make([]float64, len(b.I32))
		for i, v := range b.I32 {
			raw[i] = float64(v)
		}
	case DataTypeF32:
		raw = make([]float64, len(b.F32))
		for i, v := range b.F32 {
			raw[i] = float64(v)
		}
	case DataTypeF64:
		raw = make([]float64, len(b.F64))
		copy(raw, b.F64)
	default:
		return nil, fmt.Errorf("%w: unknown PCM data type %d", ErrInvalidPulseFormat, b.DataType)
	}
	if err := checkFinite(raw); err != nil {
		return nil, err
	}

	format := *b.Format
	dataType := b.DataType
	sourceBitDepth := b.SourceBitDepth
	frames := len(raw) / channels
	samples := make([]float64, frames*channels)
	copy(samples, raw[:frames*channels])

	write := func(samples []float64) Buffer {
		out := &PCMBuffer{
			Format:         &format,
			DataType:       dataType,
			SourceBitDepth: sourceBitDepth,
		}
		switch dataType {
		case DataTypeI8:
			out.I8 = make([]int8, len(b.I8))
			copy(out.I8, b.I8)
			for i := 0; i < len(samples); i++ {
				out.I8[i] = int8(clampRound(samples[i], math.MinInt8, math.MaxInt8))
			}
		case DataTypeI16:
			out.I16 = make([]int16, len(b.I16))
			copy(out.I16, b.I16)
			for i := 0; i < len(samples); i++ {
				out.I16[i] = int16(clampRound(samples[i], math.MinInt16, math.MaxInt16))
			}
		case DataTypeI32:
			out.I32 = make([]int32, len(b.I32))
			copy(out.I32, b.I32)
			for i := 0; i < len(samples); i++ {
				out.I32[i] = int32(clampRound(samples[i], math.MinInt32, math.MaxInt32))
			}
		case DataTypeF32:
			out.F32 = make([]float32, len(b.F32))
			copy(out.F32, b.F32)
			for i := 0; i < len(samples); i++ {
				out.F32[i] = float32(samples[i])
			}
		case DataTypeF64:
			out.F64 = make([]float64, len(b.F64))
			copy(out.F64, b.F64)
			for i := 0; i < len(samples); i++ {
				out.F64[i] = samples[i]
			}
		}
		return out
	}

	return &repairTarget{
		channels: channels,
		frames:   frames,
		samples:  samples,
		result: func() Buffer {
			return write(samples)
		},
	}, nil
}

func newFloatRepairTarget(b *FloatBuffer) (*repairTarget, error) {
	if b == nil || b.Format == nil {
		return nil, fmt.Errorf("%w: nil FloatBuffer or format", ErrInvalidPulseFormat)
	}
	channels := b.Format.NumChannels
	if channels <= 0 {
		return nil, fmt.Errorf("%w: invalid channel count %d", ErrInvalidPulseFormat, channels)
	}
	if err := checkFinite(b.Data); err != nil {
		return nil, err
	}

	format := *b.Format
	frames := len(b.Data) / channels
	samples := make([]float64, frames*channels)
	copy(samples, b.Data[:frames*channels])

	write := func(samples []float64) Buffer {
		out := &FloatBuffer{Format: &format, Data: make([]float64, len(b.Data))}
		copy(out.Data, b.Data)
		copy(out.Data, samples)
		return out
	}
	return &repairTarget{channels: channels, frames: frames, samples: samples, result: func() Buffer { return write(samples) }}, nil
}

func newFloat32RepairTarget(b *Float32Buffer) (*repairTarget, error) {
	if b == nil || b.Format == nil {
		return nil, fmt.Errorf("%w: nil Float32Buffer or format", ErrInvalidPulseFormat)
	}
	channels := b.Format.NumChannels
	if channels <= 0 {
		return nil, fmt.Errorf("%w: invalid channel count %d", ErrInvalidPulseFormat, channels)
	}

	raw := make([]float64, len(b.Data))
	for i, v := range b.Data {
		raw[i] = float64(v)
	}
	if err := checkFinite(raw); err != nil {
		return nil, err
	}

	format := *b.Format
	sourceBitDepth := b.SourceBitDepth
	frames := len(raw) / channels
	samples := make([]float64, frames*channels)
	copy(samples, raw[:frames*channels])

	write := func(samples []float64) Buffer {
		out := &Float32Buffer{
			Format:         &format,
			SourceBitDepth: sourceBitDepth,
			Data:           make([]float32, len(b.Data)),
		}
		copy(out.Data, b.Data)
		for i := 0; i < len(samples); i++ {
			out.Data[i] = float32(samples[i])
		}
		return out
	}
	return &repairTarget{channels: channels, frames: frames, samples: samples, result: func() Buffer { return write(samples) }}, nil
}

func newIntRepairTarget(b *IntBuffer) (*repairTarget, error) {
	if b == nil || b.Format == nil {
		return nil, fmt.Errorf("%w: nil IntBuffer or format", ErrInvalidPulseFormat)
	}
	channels := b.Format.NumChannels
	if channels <= 0 {
		return nil, fmt.Errorf("%w: invalid channel count %d", ErrInvalidPulseFormat, channels)
	}

	raw := make([]float64, len(b.Data))
	for i, v := range b.Data {
		raw[i] = float64(v)
	}

	format := *b.Format
	sourceBitDepth := b.SourceBitDepth
	frames := len(raw) / channels
	samples := make([]float64, frames*channels)
	copy(samples, raw[:frames*channels])

	write := func(samples []float64) Buffer {
		out := &IntBuffer{
			Format:         &format,
			SourceBitDepth: sourceBitDepth,
			Data:           make([]int, len(b.Data)),
		}
		copy(out.Data, b.Data)
		for i := 0; i < len(samples); i++ {
			out.Data[i] = int(math.Round(samples[i]))
		}
		return out
	}
	return &repairTarget{channels: channels, frames: frames, samples: samples, result: func() Buffer { return write(samples) }}, nil
}

func checkFinite(values []float64) error {
	for i, v := range values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("%w: sample %d is %v", ErrNonFinitePulseSample, i, v)
		}
	}
	return nil
}

func clampRound(value, min, max float64) float64 {
	value = math.Round(value)
	if value < min {
		return min
	}
	if value > max {
		return max
	}
	return value
}
